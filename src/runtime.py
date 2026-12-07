import onnxruntime as ort

ort.set_default_logger_severity(3)
CUDA = "CUDAExecutionProvider" in ort.get_available_providers()
if CUDA and hasattr(ort, "preload_dlls"):
    ort.preload_dlls()

def session(path, gpu=True):
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    providers = ["CPUExecutionProvider"]
    if gpu and CUDA:
        providers.insert(0, ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}))
    return ort.InferenceSession(str(path), opts, providers=providers)

def run_options(sess):
    opts = ort.RunOptions()
    if sess.get_providers()[0] == "CUDAExecutionProvider":
        opts.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    return opts