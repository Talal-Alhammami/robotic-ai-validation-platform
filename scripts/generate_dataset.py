import argparse
from robotic_ai.vision.dataset import generate_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic robot imitation dataset")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-episodes", type=int, default=24)
    parser.add_argument("--validation-episodes", type=int, default=6)
    parser.add_argument("--test-episodes", type=int, default=6)
    args = parser.parse_args()
    manifest = generate_dataset(
        output_dir=args.output,
        seed=args.seed,
        episodes={"train": args.train_episodes, "validation": args.validation_episodes,
                  "test": args.test_episodes},
    )
    print(manifest)


if __name__ == "__main__":
    main()
