import logging
from gym.envs.registration import register

logger = logging.getLogger(__name__)

#--------------------------------------------
#--> GAZEBO

#-> Eboat gymnasium_envs

# Registrar o ambiente Eboat103-v0
register(
    id='Eboat103-v0',
    entry_point='esailor_gym.envs:Eboat103_v0',
    max_episode_steps=1000000,
)

# Registrar o ambiente EboatBase
register(
    id='EboatBase-v0',
    entry_point='esailor_gym.envs:EboatBase',
    max_episode_steps=1000000,
)

# Registrar outros ambientes Eboat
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

# Registrar ambiente com agente hierárquico (HierarchicalAgent)
register(
    id='EboatHierarchical-v0',
    entry_point='esailor_gym.envs:EboatHierarchical_v0',  # Supondo que esta seja a classe do agente hierárquico
    max_episode_steps=1000000,
)

# Registrar ambiente com LowLevelAgent
register(
    id='EboatLowLevel-v0',
    entry_point='esailor_gym.envs:EboatLowLevel_v0',  # Supondo que esta seja a classe do agente de baixo nível
    max_episode_steps=1000000,
)

# Registrar ambiente com CuriosityModule
register(
    id='EboatCuriosity-v0',
    entry_point='esailor_gym.envs:EboatCuriosity_v0',  # Supondo que esta seja a classe do módulo de curiosidade
    max_episode_steps=1000000,
)

register(
    id='Eboat103-v0',
    entry_point='__main__:Eboat103_v0',  # Ajuste o caminho conforme necessário se for parte de um pacote
    max_episode_steps=1000,  # Defina o número máximo de passos para o episódio
)

# Ambiente V2: currículo de vento + correntes marítimas + obs 12D
register(
    id='EboatV2-v0',
    entry_point='esailor_gym.envs:EboatV2_v0',
    max_episode_steps=1000000,
)
