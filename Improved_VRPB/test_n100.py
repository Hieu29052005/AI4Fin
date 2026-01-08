##########################################################################################
# Machine Environment Config

DEBUG_MODE = False
USE_CUDA = not DEBUG_MODE
CUDA_DEVICE_NUM = 0


##########################################################################################
# Path Config

import os
import sys
import torch
import time
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")  # for problem_def
sys.path.insert(0, "../..")  # for utils


##########################################################################################
# import

import logging
from utils.utils import create_logger, copy_all_src

from CVRPTester import CVRPTester as Tester


##########################################################################################
# parameters


env_params = {
        'problem_size': 20,
        'pomo_size': 10,
    }

model_params = {
        'pomo_size': 10,  # Same as 'pomo' in env_params, only set for convenience of invocation
        'embedding_dim': 128,
        'sqrt_embedding_dim': 128 ** (1 / 2),
        'encoder_layer_num': 6,
        'qkv_dim': 16,
        'head_num': 8,
        'logit_clipping': 10,
        'ff_hidden_dim': 512,
        'eval_type': 'argmax',
    }

tester_params = {
        'use_cuda': USE_CUDA,
        'cuda_device_num': CUDA_DEVICE_NUM,
        'model_load': {
            'path': '/home/hieu/Downloads/Code/AI4Fintech/VRPB/Improved_VRPB/result/20251217_005623_train_cvrp_n20_with_instNorm',
            # directory path of pre-trained model and log files saved
            'epoch': 10,  # epoch version of pre-trained model to laod.
        },
        'test_episodes': 1,
        'test_batch_size': 1,
        'augmentation_enable': True,
        'aug_factor': 1,
        'aug_batch_size': 1,
        'test_data_load': {
            'enable': True,
            'filename': '../test_data/vrpb0.pt'
        },
    }
if tester_params['augmentation_enable']:
        tester_params['test_batch_size'] = tester_params['aug_batch_size']


def generate_dummy_data_if_needed():
    filename = tester_params['test_data_load']['filename']
    if not os.path.exists(filename):
        print(f"Test data file not found. Generating dummy data at: {filename}")
        if not os.path.exists(os.path.dirname(filename)):
            os.makedirs(os.path.dirname(filename))

        problem_size = env_params['problem_size']
        data = {
            'depot_xy': torch.rand(1, 1, 2),
            'node_xy': torch.rand(1, problem_size, 2),
            'node_demand': (torch.rand(1, problem_size) - 0.5) * 2 / (problem_size/2) # Random delivery/pickup
        }
        torch.save(data, filename)


logger_params = {
        'log_file': {
            'desc': str(20), # File names that can be modified as needed
            'filename': 'log.txt'
        }
    }

    ##########################################################################################
    # main
def main():
    if DEBUG_MODE:
        _set_debug_mode()

    generate_dummy_data_if_needed()

    create_logger(**logger_params)
    _print_config()

    tester = Tester(env_params=env_params,
                    model_params=model_params,
                    tester_params=tester_params)

    copy_all_src(tester.result_folder)

    tester.run()





def _set_debug_mode():
    global tester_params
    tester_params['test_episodes'] = 10

def _print_config():
    logger = logging.getLogger('root')
    logger.info('DEBUG_MODE: {}'.format(DEBUG_MODE))
    logger.info('USE_CUDA: {}, CUDA_DEVICE_NUM: {}'.format(USE_CUDA, CUDA_DEVICE_NUM))
    [logger.info(g_key + "{}".format(globals()[g_key])) for g_key in globals().keys() if g_key.endswith('params')]

    ##########################################################################################

if __name__ == "__main__":
    main()
