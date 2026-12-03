import torch.distributed as dist

LOCAL_PROCESS_GROUP = None


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def get_local_rank() -> int:
    if is_dist_avail_and_initialized():
        assert LOCAL_PROCESS_GROUP is not None, 'Local process group is not created! Please use launch() to spawn processes!'
        return dist.get_rank(group=LOCAL_PROCESS_GROUP)
    return 0


def get_local_size() -> int:
    return dist.get_world_size(group=LOCAL_PROCESS_GROUP) if is_dist_avail_and_initialized() else 1


def is_main_process() -> bool:
    return not get_rank()


def synchronize():
    if dist.get_world_size() != 1:
        if dist.get_backend() == dist.Backend.NCCL:
            dist.barrier(device_ids=[get_local_rank()])
        else:
            dist.barrier()
