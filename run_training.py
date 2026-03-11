import os
import sys
import torch

torch.cuda.empty_cache()  

# Disable CUDA cleanup to avoid destructor crash
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# Suppress abort() in CUDA cleanup
import ctypes
libc = ctypes.CDLL("libc.so.6")

try:
    # Run your training
    from lerobot.scripts.lerobot_train import main
    sys.argv = [
        'lerobot_train.py',
        '--dataset.repo_id=AHegai/dentist_tools_merged',
        '--policy.type=pi05',
        '--output_dir=./outputs/pi05_adv_dentist_tools',
        '--policy.repo_id=AHegai/ft_pi05_dentist_tools_adv',
        '--policy.pretrained_path=./models/pi05_base',
        '--policy.compile_model=false',
        '--policy.dtype=bfloat16',
        '--policy.gradient_checkpointing=true',
        '--dataset.video_backend=pyav',
        '--batch_size=4',
        '--num_workers=0',
        '--use_advantage_weighting=true',
        '--advantage_path=advantages_dentist_tools_20260310/interpolated',
        '--advantage_scale=1.0',
        '--steps=10000',  # Small number for testing
        '--advantage_token=true',
        '--advantage_token_weight=0.7',
        '--wandb.enable=true',
    ]
    main()
except SystemExit as e:
    if e.code == 0:
        print("✓ Training completed successfully!")
    else:
        print(f"Training exited with code: {e.code}")
    os._exit(0)
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    os._exit(1)
