import os
import sys
import gc
import json
import pickle
import random
import multiprocessing as mp
import neat
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

# Ensure local modules are imported first across main and spawned worker processes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed
from env_def import LidarNavEnv, MAX_STEPS
from neat_reward_wrapper import NEATRewardWrapper

# Shared Arena & NEAT Paths
CONFIG_PATH = "./locked_env_config.json"
NEAT_CFG_PATH = "./neat_reward_config.txt"
NEAT_LOG_DIR = "./neat_r_logs"
BEST_GENOME_PATH = "./models/best_neat_reward_genome.pkl"

# Phase 1: NEAT-R Evolution Settings
STUDENT_TRAIN_STEPS = 40_000
GENOME_EVAL_EPISODES = 15
GENERATIONS = 15
EVOLUTION_SEED = 42

# Parallel Genome Evaluation Settings
# Tune based on available CPU cores and GPU VRAM (4 is safe for 12 cores / 16GB RAM)
MAX_PARALLEL_GENOMES = 4

# Equation (6) Fitness Function Weights:
# f(g) = alpha * R_norm + beta * SR_test + lambda * (1 / (1 + N_collision))
FITNESS_ALPHA = 20.0
FITNESS_BETA = 60.0
FITNESS_LAMBDA = 20.0

# Theoretical return bounds per episode for R_norm normalization in [0, 1]
# Min return: -50.0 (collision) - MAX_STEPS * 1.0 (worst NEAT step penalty)
# Max return: +100.0 (goal) + MAX_STEPS * 1.0 (best NEAT step bonus)
MIN_EP_RETURN = -50.0 - float(MAX_STEPS)
MAX_EP_RETURN = 100.0 + float(MAX_STEPS)

# Phase 2: 10-Seed Full SAC Evaluation Settings
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
FULL_TRAIN_STEPS = 500_000
SAC_LOG_DIR = "./sac_lidar_logs_NEAT-R"
SAC_MODEL_DIR = "./models_NEAT-R"
N_ENVS = 8


def lock_global_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_random_seed(seed)


def load_env_config() -> dict:
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            f"{CONFIG_PATH} not found. Run run_SAC_with_constructEnv.py once first to save the arena config."
        )
    with open(CONFIG_PATH, "r") as f:
        env_config = json.load(f)
    print(f"Loaded locked environment configuration from {CONFIG_PATH}: {env_config}")
    return env_config


def evaluate_genome_fitness(
    genome,
    neat_config,
    env_config: dict,
    eval_seed: int,
    gen: int,
    genome_idx: int,
    total_genomes: int,
) -> dict:
    # Prevent PyTorch CPU thread oversubscription across parallel workers
    torch.set_num_threads(1)
    lock_global_seeds(eval_seed)

    reward_net = neat.nn.FeedForwardNetwork.create(genome, neat_config)

    def make_wrapped_env():
        base_env = LidarNavEnv(render_mode=None, randomize=True, **env_config)
        return NEATRewardWrapper(base_env, reward_net=reward_net, neat_scale=1.0)

    # Use DummyVecEnv inside multiprocessing workers (daemon workers cannot spawn SubprocVecEnv)
    vec_env = make_vec_env(
        make_wrapped_env,
        n_envs=N_ENVS,
        seed=eval_seed,
        vec_env_cls=DummyVecEnv,
        monitor_kwargs={"info_keywords": ("is_success", "is_collision")},
    )

    genome_tb_dir = os.path.join(NEAT_LOG_DIR, "genomes")
    os.makedirs(genome_tb_dir, exist_ok=True)

    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=STUDENT_TRAIN_STEPS,
        learning_starts=2_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef="auto",
        seed=eval_seed,
        verbose=0,
        tensorboard_log=genome_tb_dir,
        device="auto",
    )

    model.learn(
        total_timesteps=STUDENT_TRAIN_STEPS,
        tb_log_name=f"gen_{gen:02d}_g{genome_idx:02d}_id_{genome.key}",
        progress_bar=False,
    )
    vec_env.close()

    # Evaluate trained student policy on held-out validation episodes using NEATRewardWrapper
    # so both shaped episodic return (for R_norm) and task outcomes (SR_test, N_collision) are recorded
    eval_env = make_wrapped_env()
    successes, collisions, steps_taken, ep_returns = [], [], [], []

    for ep in range(GENOME_EVAL_EPISODES):
        obs, _ = eval_env.reset(seed=10_000 + ep)
        done = False
        ep_steps = 0
        ep_ret = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, terminated, truncated, info = eval_env.step(action)
            ep_ret += float(rew)
            ep_steps += 1
            done = terminated or truncated

        successes.append(float(info.get("is_success", False)))
        collisions.append(float(info.get("is_collision", False)))
        steps_taken.append(ep_steps)
        ep_returns.append(ep_ret)

    eval_env.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sr_test = float(np.mean(successes))
    n_collision = int(np.sum(collisions))
    coll_rate = float(np.mean(collisions))
    avg_steps = float(np.mean(steps_taken))
    mean_return = float(np.mean(ep_returns))

    # Normalize mean episode return to [0, 1]
    r_norm = float(np.clip((mean_return - MIN_EP_RETURN) / (MAX_EP_RETURN - MIN_EP_RETURN), 0.0, 1.0))

    # Equation (6): f(g) = alpha * R_norm + beta * SR_test + lambda * (1 / (1 + N_collision))
    fitness = (
        FITNESS_ALPHA * r_norm
        + FITNESS_BETA * sr_test
        + FITNESS_LAMBDA * (1.0 / (1.0 + n_collision))
    )

    metrics = {
        "genome_id": genome.key,
        "genome_idx": genome_idx,
        "fitness": float(fitness),
        "r_norm": r_norm,
        "success_rate": sr_test,
        "n_collision": n_collision,
        "collision_rate": coll_rate,
        "avg_steps": avg_steps,
    }

    print(
        f"[Gen {gen:02d} | Genome {genome_idx:02d}/{total_genomes} (ID {genome.key})] "
        f"Fitness={metrics['fitness']:.2f} | "
        f"R_norm={metrics['r_norm']:.3f} | "
        f"SR_test={metrics['success_rate']*100:.1f}% | "
        f"N_coll={metrics['n_collision']} ({metrics['collision_rate']*100:.1f}%) | "
        f"Steps={metrics['avg_steps']:.1f}",
        flush=True,
    )
    return metrics


def _eval_genome_worker(args):
    """Top-level worker wrapper for multiprocessing pool."""
    genome, neat_config, env_config, eval_seed, gen, genome_idx, total_genomes = args
    return evaluate_genome_fitness(
        genome=genome,
        neat_config=neat_config,
        env_config=env_config,
        eval_seed=eval_seed,
        gen=gen,
        genome_idx=genome_idx,
        total_genomes=total_genomes,
    )


def phase1_evolve_reward(env_config: dict):
    os.makedirs(NEAT_LOG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(BEST_GENOME_PATH), exist_ok=True)

    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        NEAT_CFG_PATH,
    )

    if os.path.exists(BEST_GENOME_PATH):
        print(f"=== Phase 1: Found existing winning genome at {BEST_GENOME_PATH}. Skipping evolution. ===")
        with open(BEST_GENOME_PATH, "rb") as f:
            saved = pickle.load(f)
        return saved["genome"], neat_config

    print()
    print("========================================================")
    print(f"  PHASE 1: PARALLEL NEAT-R EVOLUTION ({MAX_PARALLEL_GENOMES} WORKERS)")
    print("========================================================")
    lock_global_seeds(EVOLUTION_SEED)

    pop = neat.Population(neat_config)
    pop.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    pop.add_reporter(stats)

    tb_writer = SummaryWriter(log_dir=NEAT_LOG_DIR)
    gen_counter = {"gen": 0}

    # Use 'spawn' context for CUDA & cross-platform safety
    ctx = mp.get_context("spawn")

    with ctx.Pool(processes=MAX_PARALLEL_GENOMES) as pool:
        def eval_genomes_parallel(genomes, config):
            gen = gen_counter["gen"]
            total_genomes = len(genomes)

            tasks = [
                (
                    genome,
                    config,
                    env_config,
                    EVOLUTION_SEED + gen * 100 + idx,
                    gen,
                    idx + 1,
                    total_genomes,
                )
                for idx, (genome_id, genome) in enumerate(genomes)
            ]

            results = pool.map(_eval_genome_worker, tasks)

            gen_fitness, gen_rnorm, gen_succ, gen_coll, gen_steps = [], [], [], [], []
            for (_, genome), metrics in zip(genomes, results):
                genome.fitness = metrics["fitness"]
                gen_fitness.append(metrics["fitness"])
                gen_rnorm.append(metrics["r_norm"])
                gen_succ.append(metrics["success_rate"])
                gen_coll.append(metrics["collision_rate"])
                gen_steps.append(metrics["avg_steps"])

            best_idx = int(np.argmax(gen_fitness))
            tb_writer.add_scalar("neat/best_fitness", gen_fitness[best_idx], gen)
            tb_writer.add_scalar("neat/mean_fitness", float(np.mean(gen_fitness)), gen)
            tb_writer.add_scalar("neat/best_r_norm", gen_rnorm[best_idx], gen)
            tb_writer.add_scalar("neat/best_success_rate", gen_succ[best_idx], gen)
            tb_writer.add_scalar("neat/mean_success_rate", float(np.mean(gen_succ)), gen)
            tb_writer.add_scalar("neat/best_collision_rate", gen_coll[best_idx], gen)
            tb_writer.add_scalar("neat/best_avg_steps", gen_steps[best_idx], gen)
            tb_writer.flush()

            gen_counter["gen"] += 1

        winner = pop.run(eval_genomes_parallel, GENERATIONS)

    tb_writer.close()

    with open(BEST_GENOME_PATH, "wb") as f:
        pickle.dump({"genome": winner, "neat_config_path": NEAT_CFG_PATH}, f)

    print()
    print(f"Phase 1 Complete! Best reward genome saved to {BEST_GENOME_PATH}")
    return winner, neat_config


def phase2_train_and_eval_seed(winner_genome, neat_config, env_config: dict, seed: int):
    os.makedirs(SAC_LOG_DIR, exist_ok=True)
    os.makedirs(SAC_MODEL_DIR, exist_ok=True)
    model_path = os.path.join(SAC_MODEL_DIR, f"sac_neatr_model_seed_{seed}")

    if os.path.exists(f"{model_path}.zip"):
        print(f"=== [Seed {seed}] NEAT-R model already exists at {model_path}.zip. Skipping training. ===")
        return model_path

    lock_global_seeds(seed)
    ckpt_dir = os.path.join(SAC_LOG_DIR, f"checkpoints_seed_{seed}")
    os.makedirs(ckpt_dir, exist_ok=True)

    def make_wrapped_env():
        reward_net = neat.nn.FeedForwardNetwork.create(winner_genome, neat_config)
        base_env = LidarNavEnv(render_mode=None, randomize=True, **env_config)
        return NEATRewardWrapper(base_env, reward_net=reward_net, neat_scale=1.0)

    vec_env = make_vec_env(
        make_wrapped_env,
        n_envs=N_ENVS,
        seed=seed * 100,
        vec_env_cls=SubprocVecEnv,
        monitor_kwargs={"info_keywords": ("is_success", "is_collision")},
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, 50_000 // N_ENVS),
        save_path=ckpt_dir,
        name_prefix=f"sac_neatr_s{seed}",
    )

    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=FULL_TRAIN_STEPS,
        learning_starts=5_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef="auto",
        seed=seed,
        verbose=1,
        tensorboard_log=SAC_LOG_DIR,
        device="auto",
    )

    print()
    print(f"=== [Seed {seed}] Training SAC with Winning NEAT-R Reward ({FULL_TRAIN_STEPS:,} steps) ===")
    model.learn(
        total_timesteps=FULL_TRAIN_STEPS,
        callback=checkpoint_callback,
        tb_log_name=f"seed_{seed}",
        progress_bar=True,
    )

    model.save(model_path)
    vec_env.close()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"=== [Seed {seed}] Complete. Saved to {model_path}.zip ===")
    return model_path


def evaluate_final_policy(env_config: dict, model_path: str, seed: int, episodes: int = 20):
    if not os.path.exists(f"{model_path}.zip"):
        return

    eval_env = LidarNavEnv(render_mode=None, randomize=True, **env_config)
    model = SAC.load(model_path)

    successes, collisions, timeouts, steps_list = [], [], [], []
    for ep in range(episodes):
        obs, _ = eval_env.reset(seed=seed * 1000 + ep)
        done = False
        ep_steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _rew, terminated, truncated, info = eval_env.step(action)
            ep_steps += 1
            done = terminated or truncated

        successes.append(float(info.get("is_success", False)))
        collisions.append(float(info.get("is_collision", False)))
        timeouts.append(float(truncated and not terminated))
        steps_list.append(ep_steps)

    eval_env.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[NEAT-R Seed {seed}] Eval ({episodes} eps): "
        f"Success = {np.mean(successes)*100:.1f}% | "
        f"Collision = {np.mean(collisions)*100:.1f}% | "
        f"Timeout = {np.mean(timeouts)*100:.1f}% | "
        f"Steps = {np.mean(steps_list):.1f}"
    )


if __name__ == "__main__":
    env_config = load_env_config()

    # Phase 1: Evolve the reward function in parallel (or load if already evolved)
    winner_genome, neat_config = phase1_evolve_reward(env_config)

    # Phase 2: Train and evaluate across all 10 seeds using the evolved reward
    print()
    print("========================================================")
    print("  PHASE 2: 10-SEED SAC TRAINING WITH EVOLVED NEAT-R")
    print("========================================================")
    for seed in SEEDS:
        saved_model_path = phase2_train_and_eval_seed(winner_genome, neat_config, env_config, seed)
        evaluate_final_policy(env_config, saved_model_path, seed, episodes=20)
