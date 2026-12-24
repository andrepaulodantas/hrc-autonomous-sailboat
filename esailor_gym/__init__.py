import logging
from gym.envs.registration import register

logger = logging.getLogger(__name__)

#--------------------------------------------
#--> GAZEBO

#-> Eboat gymnasium_envs

# Register the Eboat103-v0 environment
register(
    id='Eboat103-v0',
    entry_point='esailor_gym.envs:Eboat103_v0',
    max_episode_steps=1000000,
)

# Register the EboatBase environment
register(
    id='EboatBase-v0',
    entry_point='esailor_gym.envs:EboatBase',
    max_episode_steps=1000000,
)

# Register the other Eboat environments
register(
    id='Eboat93-v0',
    entry_point='esailor_gym.envs:Eboat93_v0',
    max_episode_steps=1000000,
)

register(
    id='Eboat101-v0',
    entry_point='esailor_gym.envs:Eboat101_v0',
    max_episode_steps=1000000,
)

register(
    id='Eboat102-v0',
    entry_point='esailor_gym.envs:Eboat102_v0',
    max_episode_steps=1000000,
)

# Register the environment with the hierarchical agent (HierarchicalAgent)
register(
    id='EboatHierarchical-v0',
    entry_point='esailor_gym.envs:EboatHierarchical_v0',  # Assuming this is the hierarchical-agent class
    max_episode_steps=1000000,
)

# Register the environment with LowLevelAgent
register(
    id='EboatLowLevel-v0',
    entry_point='esailor_gym.envs:EboatLowLevel_v0',  # Assuming this is the low-level-agent class
    max_episode_steps=1000000,
)

# Register the environment with CuriosityModule
register(
    id='EboatCuriosity-v0',
    entry_point='esailor_gym.envs:EboatCuriosity_v0',  # Assuming this is the curiosity-module class
    max_episode_steps=1000000,
)

register(
    id='Eboat103-v0',
    entry_point='__main__:Eboat103_v0',  # Adjust the path as needed if it is part of a package
    max_episode_steps=1000,  # Maximum number of steps per episode
)

# V2 environment: wind curriculum + ocean currents + 12D observation
register(
    id='EboatV2-v0',
    entry_point='esailor_gym.envs:EboatV2_v0',
    max_episode_steps=1000000,
)
