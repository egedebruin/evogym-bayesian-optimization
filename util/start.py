import argparse
from datetime import datetime

import numpy as np

from configs import config
from util.logger_setup import logger


def read_args():
	parser = argparse.ArgumentParser()
	parser.add_argument('--learn', help='Number learn generations.', required=True, type=int)
	parser.add_argument('--inherit-samples', help='Number of samples to inherit.', required=True, type=int)
	parser.add_argument('--repetition', help='Experiment number.', required=True, type=int)
	parser.add_argument('--environment', help='Environment', required=True, type=str)
	parser.add_argument('--inherit-type', help='Inheritance type', required=True, type=str)
	parser.add_argument('--social-pool', help='Pool of robots to inherit', required=True, type=int)
	parser.add_argument('--learn-method', help='Controller learn method', required=True, type=str)
	parser.add_argument('--inherit-alpha', help='Alpha for inherited parameters', required=False, type=float)
	parser.add_argument('--kappa', help='Kappa for UCB', required=False, type=float)
	parser.add_argument('--random-learn', help='Learn only with random controllers', required=False, type=int)
	parser.add_argument('--bo-restarts', help='Number of restarts for the BO sample finder', required=False, type=int)
	parser.add_argument('--change-prob', help='Changing probability per block in changing environment', required=False, type=float)
	parser.add_argument('--min-mutation', help='Morphology mutation minimum', required=False, type=int)
	parser.add_argument('--max-mutation', help='Morphology mutation maximum', required=False, type=int)
	parser.add_argument('--short', help='Fewer function evaluations', required=False, type=int)
	parser.add_argument('--min-steps', help='Min steps in randomstep environment', required=False, type=int)
	parser.add_argument('--max-steps', help='Max steps in randomstep environment', required=False,
						type=int)
	parser.add_argument('--global-controller', help='Use the global controller instead of the local controller', required=False, type=int)
	parser.add_argument('--neighbour-vision', help='Number of voxels a voxel sees in modular controler', required=False, type=int)
	parser.add_argument('--git-branch', help='Git branch', required=False, type=str, default="main")

	args = parser.parse_args()
	config.LEARN_ITERATIONS = args.learn
	config.INHERIT_SAMPLES = args.inherit_samples
	config.ENVIRONMENT = args.environment
	config.INHERIT_TYPE = args.inherit_type
	config.SOCIAL_POOL = args.social_pool
	config.LEARN_METHOD = args.learn_method
	config.WRITE_RANDOM_ENV = True

	extra = ''
	if args.inherit_alpha:
		config.LEARN_INHERITED_ALPHA = args.inherit_alpha
		extra += "_alpha-" + str(args.inherit_alpha)
	if args.kappa:
		config.LEARN_KAPPA = args.kappa
		extra += "_kappa-" + str(args.kappa)
	if args.random_learn:
		config.RANDOM_LEARNING = args.random_learn == 1
		extra += "_random-" + str(args.random_learn)
	if args.change_prob:
		config.CHANGE_PROB = args.change_prob
		extra += "_changing-" + str(args.change_prob)
	if args.min_mutation:
		config.MIN_MUTATION = args.min_mutation
		extra += "_minmutation-" + str(args.min_mutation)
	if args.max_mutation:
		config.MAX_MUTATION = args.max_mutation
		extra += "_maxmutation-" + str(args.max_mutation)
	if args.min_steps and args.max_steps:
		config.STEPS_CHANGE_DEGREE = [args.min_steps, args.max_steps]
		extra += "_stepsinterval-" + str(args.min_steps) + "," + str(args.max_steps)
	if args.global_controller is not None:
		config.GLOBAL_CONTROLLER = args.global_controller == 1
		extra += "_global-" + str(args.global_controller)
	if args.neighbour_vision is not None:
		config.MODULAR_NEIGHBOUR_VISION = args.neighbour_vision
		extra += "_vision-" + str(args.neighbour_vision)
	if args.bo_restarts:
		config.BO_RESTARTS = args.bo_restarts
	else:
		config.BO_RESTARTS = 1
	if args.short:
		config.FUNCTION_EVALUATIONS = 100000
		extra += "_short-" + str(args.short)
	config.FOLDER = f"results/{args.git_branch}/learn-{args.learn}_inherit-{args.inherit_samples}_type-{args.inherit_type}_pool-{args.social_pool}_environment-{args.environment}_method-{args.learn_method}{extra}_repetition-{args.repetition}/"

def make_rng_seed():
	seed = int(datetime.now().timestamp() * 1e6) % 2**32
	logger.info(f"Random Seed: {seed}")
	return np.random.Generator(np.random.PCG64(seed))