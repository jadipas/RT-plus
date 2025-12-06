import torch
import gc


def print_gpu_memory_state():
    """Print detailed GPU memory usage statistics"""
    if torch.cuda.is_available():
        print("\nGPU Memory Usage:")
        print(f"Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        print(f"Cached: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
        print(
            f"Free: {torch.cuda.get_device_properties(0).total_memory / 1024**3 - torch.cuda.memory_allocated(0) / 1024**3:.2f} GB"
        )


def memory_cleanup():
    """Attempt to free up GPU memory"""
    gc.collect()
    torch.cuda.empty_cache()
    print_gpu_memory_state()


def trace_memory_usage(func):
    """Decorator to track memory usage before and after function execution"""

    def wrapper(*args, **kwargs):
        print(f"\nBefore {func.__name__}:")
        print_gpu_memory_state()

        result = func(*args, **kwargs)

        print(f"\nAfter {func.__name__}:")
        print_gpu_memory_state()
        return result

    return wrapper


# Modified predict_velocities method with memory tracking
@trace_memory_usage
def predict_velocities_debug(self, *args, **kwargs):
    try:
        return self.model.predict_velocities(*args, **kwargs)
    except torch.cuda.OutOfMemoryError as e:
        print("\nOut of memory error occurred!")
        print_gpu_memory_state()
        memory_cleanup()
        raise e
