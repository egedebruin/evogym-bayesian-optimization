import ast
import math

import numpy as np

from configs import config
from robot.brain import Brain


class BrainNN(Brain):
    NUMBER_OF_INPUT_NEURONS = int(4 * math.pow(2 * config.MODULAR_NEIGHBOUR_VISION + 1, 2) + 2)
    NUMBER_OF_HIDDEN_NEURONS = 10
    NUMBER_OF_OUTPUT_NEURONS = 1
    GLOBAL_CONTROLLER = False

    CRITIC_NUMBER_OF_INPUT_NEURONS = (NUMBER_OF_INPUT_NEURONS + NUMBER_OF_OUTPUT_NEURONS) * 25
    CRITIC_NUMBER_OF_HIDDEN1_NEURONS = 128
    CRITIC_NUMBER_OF_HIDDEN2_NEURONS = 64
    CRITIC_NUMBER_OF_OUTPUT_NEURONS = 1
    
    weights: dict
    biases: dict

    def random_brain(self, max_size, rng):
        self.weights = {'hidden': [rng.random() for _ in range(BrainNN.NUMBER_OF_INPUT_NEURONS * BrainNN.NUMBER_OF_HIDDEN_NEURONS)],
                        'output': [rng.random() for _ in range(BrainNN.NUMBER_OF_HIDDEN_NEURONS * BrainNN.NUMBER_OF_OUTPUT_NEURONS)],
                        'critic_hidden': [rng.random() for _ in range(BrainNN.CRITIC_NUMBER_OF_INPUT_NEURONS * BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS)],
                        'critic_hidden2': [rng.random() for _ in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS * BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS)],
                        'critic_output': [rng.random() for _ in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS * BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS)]}

        self.biases = {'hidden': [rng.random() for _ in range(BrainNN.NUMBER_OF_HIDDEN_NEURONS)],
                       'output': [rng.random() for _ in range(BrainNN.NUMBER_OF_OUTPUT_NEURONS)],
                       'critic_hidden': [rng.random() for _ in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS)],
                       'critic_hidden2': [rng.random() for _ in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS)],
                       'critic_output': [rng.random() for _ in range(BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS)]}

    def replace_parameters(self, parameters_string):
        self.weights = ast.literal_eval(parameters_string.split('|')[0])
        self.biases = ast.literal_eval(parameters_string.split('|')[1])

    def mutate(self, rng):
        for key, key_weights in self.weights.items():
            for i in range(len(key_weights)):
                self.weights[key][i] = np.clip(key_weights[i] + rng.normal(loc=0, scale=config.MUTATION_STD), 0, 1)

        for key, key_biases in self.biases.items():
            for i in range(len(key_biases)):
                self.biases[key][i] = np.clip(key_biases[i] + rng.normal(loc=0, scale=config.MUTATION_STD), 0, 1)

    def to_next_point(self, actuator_indices):
        next_point = {}
        for i in range(BrainNN.NUMBER_OF_HIDDEN_NEURONS):
            next_point['hidden-bias_' + str(i)] = self.biases['hidden'][i]
            for j in range(BrainNN.NUMBER_OF_INPUT_NEURONS):
                next_point['hidden_' + str(j) + '_' + str(i)] = self.weights['hidden'][i * BrainNN.NUMBER_OF_INPUT_NEURONS + j]

        for i in range(BrainNN.NUMBER_OF_OUTPUT_NEURONS):
            next_point['output-bias_' + str(i)] = self.biases['output'][i]
            for j in range(BrainNN.NUMBER_OF_HIDDEN_NEURONS):
                next_point['output_' + str(j) + '_' + str(i)] = self.weights['output'][i * BrainNN.NUMBER_OF_HIDDEN_NEURONS + j]

        for i in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS):
            next_point['critic_hidden-bias_' + str(i)] = self.biases['critic_hidden'][i]
            for j in range(BrainNN.CRITIC_NUMBER_OF_INPUT_NEURONS):
                next_point['critic_hidden_' + str(j) + '_' + str(i)] = self.weights['critic_hidden'][i * BrainNN.CRITIC_NUMBER_OF_INPUT_NEURONS + j]

        for i in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS):
            next_point['critic_hidden2-bias_' + str(i)] = self.biases['critic_hidden2'][i]
            for j in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS):
                next_point['critic_hidden2_' + str(j) + '_' + str(i)] = self.weights['critic_hidden2'][i * BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS + j]

        for i in range(BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS):
            next_point['critic_output-bias_' + str(i)] = self.biases['critic_output'][i]
            for j in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS):
                next_point['critic_output_' + str(j) + '_' + str(i)] = self.weights['critic_output'][i * BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS + j]

        return next_point

    def to_string(self):
        weights = {key: value for key, value in self.weights.items() if 'critic' not in key}
        biases = {key: value for key, value in self.biases.items() if 'critic' not in key}
        return f"{str(weights)}|{str(biases)}"

    @staticmethod
    def get_p_bounds(actuator_indices):
        pbounds = {}
        for i in range(BrainNN.NUMBER_OF_HIDDEN_NEURONS):
            pbounds['hidden-bias_' + str(i)] = (0, 1)
            for j in range(BrainNN.NUMBER_OF_INPUT_NEURONS):
                pbounds['hidden_' + str(j) + '_' + str(i)] = (0, 1)

        for i in range(BrainNN.NUMBER_OF_OUTPUT_NEURONS):
            pbounds['output-bias_' + str(i)] = (0, 1)
            for j in range(BrainNN.NUMBER_OF_HIDDEN_NEURONS):
                pbounds['output_' + str(j) + '_' + str(i)] = (0, 1)

        for i in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS):
            pbounds['critic_hidden-bias_' + str(i)] = (0, 1)
            for j in range(BrainNN.CRITIC_NUMBER_OF_INPUT_NEURONS):
                pbounds['critic_hidden_' + str(j) + '_' + str(i)] = (0, 1)

        for i in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS):
            pbounds['critic_hidden2-bias_' + str(i)] = (0, 1)
            for j in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS):
                pbounds['critic_hidden2_' + str(j) + '_' + str(i)] = (0, 1)

        for i in range(BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS):
            pbounds['critic_output-bias_' + str(i)] = (0, 1)
            for j in range(BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS):
                pbounds['critic_output_' + str(j) + '_' + str(i)] = (0, 1)

        return pbounds

    @staticmethod
    def next_point_to_all_values(next_point, actuator_indices):

        args = {'hidden_weights': np.zeros(shape=(BrainNN.NUMBER_OF_INPUT_NEURONS, BrainNN.NUMBER_OF_HIDDEN_NEURONS)), 'hidden_biases': np.zeros(shape=(1, BrainNN.NUMBER_OF_HIDDEN_NEURONS)),
                'output_weights': np.zeros(shape=(BrainNN.NUMBER_OF_HIDDEN_NEURONS, BrainNN.NUMBER_OF_OUTPUT_NEURONS)), 'output_biases': np.zeros(shape=(1, BrainNN.NUMBER_OF_OUTPUT_NEURONS)),
                'critic_hidden_weights': np.zeros(shape=(BrainNN.CRITIC_NUMBER_OF_INPUT_NEURONS, BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS)), 'critic_hidden_biases': np.zeros(shape=(1, BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS)),
                'critic_hidden2_weights': np.zeros(shape=(BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS, BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS)), 'critic_hidden2_biases': np.zeros(shape=(1, BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS)),
                'critic_output_weights': np.zeros(shape=(BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS, BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS)), 'critic_output_biases': np.zeros(shape=(1, BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS))}

        for key, value in next_point.items():
            if 'critic_hidden2-bias' in key:
                position = key.split('_')[2]
                args['critic_hidden2_biases'][0][int(position)] = value * 0.02 - 0.01
                continue
            if 'critic_hidden2' in key:
                position_0, position_1 = key.split('_')[2:]
                args['critic_hidden2_weights'][int(position_0)][int(position_1)] = value * 0.2 - 0.1
                continue
            if 'critic_hidden-bias' in key:
                position = key.split('_')[2]
                args['critic_hidden_biases'][0][int(position)] = value * 0.02 - 0.01
                continue
            if 'critic_hidden' in key:
                position_0, position_1 = key.split('_')[2:]
                args['critic_hidden_weights'][int(position_0)][int(position_1)] = value * 0.2 - 0.1
                continue
            if 'critic_output-bias' in key:
                position = key.split('_')[2]
                args['critic_output_biases'][0][int(position)] = value * 0.02 - 0.01
                continue
            if 'critic_output' in key:
                position_0, position_1 = key.split('_')[2:]
                args['critic_output_weights'][int(position_0)][int(position_1)] = value * 0.2 - 0.1
                continue
            if 'hidden-bias' in key:
                position = key.split('_')[1]
                args['hidden_biases'][0][int(position)] = value * 0.2 - 0.1
                continue
            if 'output-bias' in key:
                position = key.split('_')[1]
                args['output_biases'][0][int(position)] = value * 2 - 1
                continue
            if 'hidden' in key:
                position_0, position_1 = key.split('_')[1:]
                args['hidden_weights'][int(position_0)][int(position_1)] = value * 2 - 1
                continue
            if 'output' in key:
                position_0, position_1 = key.split('_')[1:]
                args['output_weights'][int(position_0)][int(position_1)] = value * 4 - 2
                continue

        return args

    @staticmethod
    def all_values_to_next_point(controller_values):
        next_point = {}
        for position, value in enumerate(controller_values['hidden_biases'][0]):
            adjusted_value = (value + 0.1) / 0.2
            next_point[f'hidden-bias_{position}'] = adjusted_value
        for position, value in enumerate(controller_values['output_biases'][0]):
            adjusted_value = (value + 1) / 2
            next_point[f'output-bias_{position}'] = adjusted_value
        for position_0, nested_list in enumerate(controller_values['hidden_weights']):
            for position_1, value in enumerate(nested_list):
                adjusted_value = (value + 1) / 2
                next_point[f'hidden_{position_0}_{position_1}'] = adjusted_value
        for position_0, nested_list in enumerate(controller_values['output_weights']):
            for position_1, value in enumerate(nested_list):
                adjusted_value = (value + 2) / 4
                next_point[f'output_{position_0}_{position_1}'] = adjusted_value

        for position, value in enumerate(controller_values['critic_hidden_biases'][0]):
            adjusted_value = (value + 0.01) / 0.02
            next_point[f'critic_hidden-bias_{position}'] = adjusted_value
        for position, value in enumerate(controller_values['critic_hidden2_biases'][0]):
            adjusted_value = (value + 0.01) / 0.02
            next_point[f'critic_hidden2-bias_{position}'] = adjusted_value
        for position, value in enumerate(controller_values['critic_output_biases'][0]):
            adjusted_value = (value + 0.01) / 0.02
            next_point[f'critic_output-bias_{position}'] = adjusted_value
        for position_0, nested_list in enumerate(controller_values['critic_hidden_weights']):
            for position_1, value in enumerate(nested_list):
                adjusted_value = (value + 0.1) / 0.2
                next_point[f'critic_hidden_{position_0}_{position_1}'] = adjusted_value
        for position_0, nested_list in enumerate(controller_values['critic_hidden2_weights']):
            for position_1, value in enumerate(nested_list):
                adjusted_value = (value + 0.1) / 0.2
                next_point[f'critic_hidden2_{position_0}_{position_1}'] = adjusted_value
        for position_0, nested_list in enumerate(controller_values['critic_output_weights']):
            for position_1, value in enumerate(nested_list):
                adjusted_value = (value + 0.1) / 0.2
                next_point[f'critic_output_{position_0}_{position_1}'] = adjusted_value

        return next_point

    @staticmethod
    def make_global():
        BrainNN.GLOBAL_CONTROLLER = True
        BrainNN.NUMBER_OF_INPUT_NEURONS = 102 # TODO: One-hot coded vector for material
        BrainNN.NUMBER_OF_HIDDEN_NEURONS = 32
        BrainNN.NUMBER_OF_OUTPUT_NEURONS = 25

        BrainNN.CRITIC_NUMBER_OF_INPUT_NEURONS = BrainNN.NUMBER_OF_INPUT_NEURONS + BrainNN.NUMBER_OF_OUTPUT_NEURONS
        BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS = 128
        BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS = 64
        BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS = 1

    @staticmethod
    def set_modular_vision():
        BrainNN.GLOBAL_CONTROLLER = False
        BrainNN.NUMBER_OF_INPUT_NEURONS = int(4 * math.pow(2 * config.MODULAR_NEIGHBOUR_VISION + 1, 2) + 2)
        BrainNN.NUMBER_OF_HIDDEN_NEURONS = int(0.4 * BrainNN.NUMBER_OF_INPUT_NEURONS)
        BrainNN.NUMBER_OF_OUTPUT_NEURONS = 1

        BrainNN.CRITIC_NUMBER_OF_INPUT_NEURONS = (BrainNN.NUMBER_OF_INPUT_NEURONS + BrainNN.NUMBER_OF_OUTPUT_NEURONS) * 25
        BrainNN.CRITIC_NUMBER_OF_HIDDEN1_NEURONS = 128
        BrainNN.CRITIC_NUMBER_OF_HIDDEN2_NEURONS = 64
        BrainNN.CRITIC_NUMBER_OF_OUTPUT_NEURONS = 1