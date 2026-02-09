import os
from config import CFG
from utils import set_seed, ensure_dirs
from train import run_training
from inference import run_inference

def main():
    ensure_dirs()
    set_seed(CFG.seed)

    mode = CFG.mode.lower().strip()
    print(f"Device: {CFG.device}")
    print(f"Mode: {mode}")
    print(f"Output dir: {CFG.output_root}")

    if mode in ("train", "train_and_infer"):
        print("Starting training phase...")
        run_training()
    
    if mode in ("infer", "train_and_infer"):
        print("Starting inference phase...")
        run_inference()

if __name__ == "__main__":
    main()
