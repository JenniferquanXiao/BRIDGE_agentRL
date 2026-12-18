# Copyright 2025 Individual Contributor: Thibaut Barroyer
#
# Modified for BRIDGE search training and evaluation.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Local and Ray reward entry points used by the pinned trainer."""

import ray
from bridge.workers.reward_manager import VTSearchQAEMRewardManager


def load_reward_manager(config, tokenizer):
    if config.reward_model.reward_manager != "qa_em":
        raise ValueError("The search recipes require the qa_em reward")
    return VTSearchQAEMRewardManager(tokenizer)


def compute_reward(data, reward_fn):
    result = reward_fn(data, return_dict=True)
    return result["reward_tensor"], result["reward_extra_info"]


@ray.remote(num_cpus=1)
def compute_reward_async(data, config=None, tokenizer=None, reward_fn=None):
    if reward_fn is None:
        reward_fn = load_reward_manager(config, tokenizer)
    return compute_reward(data, reward_fn)
