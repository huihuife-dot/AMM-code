import torch
import random
import numpy as np

def init_seed(seed):
    """ [TRANSLATED: 初始化随机种子以确保训练和测试的可重复性

    Args:
        seed: 随机种子值
    ] """
    torch.cuda.cudnn_enabled = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def str_to_bool(value):
    """ [TRANSLATED: 将字符串转换为布尔值

    Args:
        value: 输入值（可以是布尔值或字符串）

    Returns:
        bool: 转换后的布尔值

    Raises:
        ValueError: 如果输入值不是有效的布尔值
    ] """
    if isinstance(value, bool):
        return value
    if value.lower() in {'false', 'f', '0', 'no', 'n'}:
        return False
    elif value.lower() in {'true', 't', '1', 'yes', 'y'}:
        return True
    raise ValueError(f'{value} is not a valid boolean value')

def init_device(opt):
    """ [TRANSLATED: 初始化设备（GPU或CPU）

    Args:
        opt: 配置选项对象

    Returns:
        opt: 更新后的配置选项对象
    ] """
    if torch.cuda.is_available():
        opt.cuda = True
        torch.cuda.set_device(int(opt.device[5]))
    else:
        opt.cuda = False
        opt.device = 'cpu'
    return opt

def init_optim(model, opt):
    ''' [TRANSLATED: 初始化优化器
    ] '''
    return torch.optim.Adam(params=model.parameters(),lr=opt.lr_init)

def init_lr_scheduler(optim, opt):
    ''' [TRANSLATED: 初始化学习率调度器
    ] '''
    #return torch.optim.lr_scheduler.StepLR(optimizer=optim,gamma=opt.lr_scheduler_rate,step_size=opt.lr_scheduler_step)
    return torch.optim.lr_scheduler.MultiStepLR(optimizer=optim, milestones=opt.lr_decay_steps,
                                                gamma = opt.lr_scheduler_rate)

def print_model_parameters(model, only_num = True):
    ''' [TRANSLATED: 打印模型参数信息

    Args:
        model: model
        only_num: 是否只打印参数数量
    ] '''
    print('*****************Model Parameter*****************')
    if not only_num:
        for name, param in model.named_parameters():
            print(name, param.shape, param.requires_grad)
    total_num = sum([param.nelement() for param in model.parameters()])
    print('Total params num: {}'.format(total_num))
    print('*****************Finish Parameter****************')
    return total_num

def get_memory_usage(device):
    ''' [TRANSLATED: 获取GPU内存使用情况

    Args:
        device: GPU设备

    Returns:
        tuple: (已分配内存, 缓存内存) 单位MB
    ] '''
    allocated_memory = torch.cuda.memory_allocated(device) / (1024*1024.)
    cached_memory = torch.cuda.memory_cached(device) / (1024*1024.)
    return allocated_memory, cached_memory
    #print('Allocated Memory: {:.2f} MB, Cached Memory: {:.2f} MB'.format(allocated_memory, cached_memory))