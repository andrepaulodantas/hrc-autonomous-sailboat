# Load and analyze data
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os
import numpy as np
from cycler import cycler
import matplotlib.ticker as mticker


def calculate_variations(data):
    """Calcula as variações entre medidas consecutivas"""
    return np.diff(data)


def analyze_trajectories():
    try:
        current_dir = os.getcwd()
        print(f"Current directory: {current_dir}")

        # Encontrar arquivos de trajetória, mantendo apenas o mais recente por método
        method_files = {}  # Dicionário para armazenar {método: arquivo mais recente}

        for f in os.listdir(current_dir):
            if f.startswith('trajectory_data_wind_') and f.endswith('.csv'):
                try:
                    df = pd.read_csv(os.path.join(current_dir, f))
                    method = df['control_method'].iloc[0]
                    file_time = os.path.getmtime(os.path.join(current_dir, f))

                    # Se o método já existe, manter apenas o arquivo mais recente
                    if method not in method_files or file_time > method_files[method][1]:
                        method_files[method] = (f, file_time)
                except Exception as e:
                    print(f"Error reading {f}: {str(e)}")

        # Extrair apenas os nomes dos arquivos mais recentes
        all_files = [info[0] for info in method_files.values()]

        print("\nFiles selected for analysis:")
        for method, (file, _) in method_files.items():
            print(f"- {method}: {file}")

        if not all_files:
            print("\nNo trajectory files found!")
            return

        # Definir cores e estilos consistentes para cada método
        method_colors = {
            'HRC-PPO+APF': '#1f77b4',  # azul
            'ACO_PID': '#ff7f0e',      # laranja
            'A*_PID': '#2ca02c',       # verde
            'APF_PPO': '#d62728'       # vermelho
        }

        # Definir estilos de linha para cada método
        method_styles = {
            'HRC-PPO+APF': '-',        # linha sólida
            'ACO_PID': '--',           # linha tracejada
            'A*_PID': '-.',            # linha traço-ponto
            'APF_PPO': ':'             # linha pontilhada
        }

        # Definir marcadores para cada método
        method_markers = {
            'HRC-PPO+APF': 'o',        # círculo
            'ACO_PID': 's',            # quadrado
            'A*_PID': '^',             # triângulo
            'APF_PPO': 'D'             # diamante
        }

        # Carregar todos os dados em DataFrames
        dataframes = {}
        max_duration = 0

        for file in all_files:
            try:
                df = pd.read_csv(os.path.join(current_dir, file))
                method = df['control_method'].iloc[0]

                # Normalizar o timestamp para começar de 0
                df['normalized_time'] = df['timestamp'] - \
                    df['timestamp'].iloc[0]

                # Remover valores NaN
                df = df.dropna(subset=['x_position', 'y_position', 'surge_velocity',
                                       'boom_angle', 'rudder_angle', 'apparent_wind_angle'])

                # Atualizar a duração máxima para normalização posterior
                if df['normalized_time'].max() > max_duration:
                    max_duration = df['normalized_time'].max()

                dataframes[method] = df
                print(f"Loaded {len(df)} data points for {method}")
            except Exception as e:
                print(f"Error processing {file}: {str(e)}")

        # Normalizar o tempo para que todos os métodos tenham a mesma escala relativa
        for method, df in dataframes.items():
            # Escalar o tempo para que todos os métodos terminem em 100
            scale_factor = 100.0 / max_duration
            df['scaled_time'] = df['normalized_time'] * scale_factor
            dataframes[method] = df

        # Configuração global do matplotlib para um estilo mais científico
        plt.rcParams.update({
            'font.family': 'serif',
            'font.serif': ['Computer Modern Roman', 'Times New Roman'],
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.titlesize': 16,
            'figure.figsize': (12, 8),
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'figure.constrained_layout.use': True,
            'axes.grid': True,
            'grid.alpha': 0.3,
            'axes.axisbelow': True,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'lines.linewidth': 2.5,
            'lines.markersize': 8
        })

        # Criar análise comparativa em PDF
        with PdfPages('trajectory_comparison.pdf') as pdf:
            # Página 1: Trajetória
            fig, ax = plt.subplots(figsize=(12, 10))

            # Definir posições fixas dos obstáculos
            obstacle_positions = [(20, 0), (25, 10), (20, 2),
                                  (30, -5), (20, -2), (20, -5), (20, -7), (20, -10)]

            # Plotar trajetórias
            for method, df in dataframes.items():
                color = method_colors.get(method, None)
                linestyle = method_styles.get(method, '-')
                marker = method_markers.get(method, 'o')

                # Usar marcadores apenas em alguns pontos para não sobrecarregar o gráfico
                marker_frequency = max(1, len(df) // 10)

                ax.plot(df['x_position'], df['y_position'],
                        label=method, alpha=0.9, linewidth=2.5,
                        color=color, linestyle=linestyle,
                        marker=marker, markevery=marker_frequency,
                        markersize=8, markerfacecolor='white',
                        markeredgewidth=1.5, markeredgecolor=color)

                # Plotar waypoints apenas uma vez (usando o primeiro método)
                if method == list(dataframes.keys())[0]:
                    waypoints_x = df['waypoint_x'].unique()
                    waypoints_y = df['waypoint_y'].unique()
                    for wx, wy in zip(waypoints_x, waypoints_y):
                        if not np.isnan(wx) and not np.isnan(wy):
                            ax.scatter(wx, wy, color='darkred', marker='*',
                                       s=200, label='Waypoints', zorder=5,
                                       edgecolor='black', linewidth=1)
                            break

            # Plotar obstáculos
            for i, obs_pos in enumerate(obstacle_positions):
                rect = plt.Rectangle((obs_pos[0] - 0.5, obs_pos[1] - 0.5), 1.5,
                                     1.5, color='navy', alpha=0.7,
                                     label="Obstacle" if i == 0 else "",
                                     zorder=4, edgecolor='black', linewidth=1)
                ax.add_patch(rect)

            ax.set_title('Trajectory Comparison', fontsize=16,
                         pad=20, fontweight='bold')
            ax.set_xlabel('X Position (m)', fontsize=14)
            ax.set_ylabel('Y Position (m)', fontsize=14)

            # Ajustar limites dos eixos para melhor visualização
            x_min = min([df['x_position'].min()
                        for df in dataframes.values()]) - 5
            x_max = max([df['x_position'].max()
                        for df in dataframes.values()]) + 5
            y_min = min([df['y_position'].min()
                        for df in dataframes.values()]) - 5
            y_max = max([df['y_position'].max()
                        for df in dataframes.values()]) + 5

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)

            # Remover duplicados da legenda
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            # Posicionar a legenda no canto superior direito
            legend = ax.legend(by_label.values(), by_label.keys(), fontsize=12,
                               loc='upper right', framealpha=0.9, fancybox=True,
                               shadow=True, ncol=1)

            # Adicionar grade com estilo mais suave
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # Página 2: Velocidade
            fig, ax = plt.subplots(figsize=(12, 8))

            for method, df in dataframes.items():
                color = method_colors.get(method, None)
                linestyle = method_styles.get(method, '-')
                marker = method_markers.get(method, 'o')

                # Usar marcadores apenas em alguns pontos para não sobrecarregar o gráfico
                marker_frequency = max(1, len(df) // 10)

                ax.plot(df['scaled_time'], df['surge_velocity'],
                        label=method, alpha=0.9, linewidth=2.5,
                        color=color, linestyle=linestyle,
                        marker=marker, markevery=marker_frequency,
                        markersize=8, markerfacecolor='white',
                        markeredgewidth=1.5, markeredgecolor=color)

            ax.set_title('Velocity Comparison', fontsize=16,
                         pad=20, fontweight='bold')
            ax.set_xlabel('Time (s)', fontsize=14)
            ax.set_ylabel('Velocity (m/s)', fontsize=14)

            # Posicionar a legenda no canto superior direito
            legend = ax.legend(fontsize=12, loc='upper right', framealpha=0.9,
                               fancybox=True, shadow=True, ncol=1)

            # Adicionar grade com estilo mais suave
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

            # Definir limites do eixo y para melhor visualização
            y_max = max([df['surge_velocity'].max()
                        for df in dataframes.values()]) * 1.1
            ax.set_ylim(0, y_max)

            # Definir limites do eixo x para melhor visualização
            ax.set_xlim(0, 100)

            # Adicionar ticks mais frequentes no eixo x
            ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))

            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # Página 3: Análise do Leme
            fig, ax = plt.subplots(figsize=(12, 8))

            for method, df in dataframes.items():
                color = method_colors.get(method, None)
                linestyle = method_styles.get(method, '-')
                marker = method_markers.get(method, 'o')

                # Calcular variações e normalizar
                if len(df) > 1:  # Verificar se há dados suficientes
                    rudder_variations = np.abs(
                        calculate_variations(df['rudder_angle']))
                    # Normaliza pela variação máxima possível
                    rudder_variations = rudder_variations / 120.0

                    # Usar o mesmo tamanho de array para x e y
                    time_scaled = df['scaled_time'].iloc[1:]
                    if len(time_scaled) > len(rudder_variations):
                        time_scaled = time_scaled[:len(
                            rudder_variations)]
                    elif len(rudder_variations) > len(time_scaled):
                        rudder_variations = rudder_variations[:len(
                            time_scaled)]

                    # Usar marcadores apenas em alguns pontos para não sobrecarregar o gráfico
                    marker_frequency = max(1, len(time_scaled) // 10)

                    ax.plot(time_scaled, rudder_variations,
                            label=method, alpha=0.9, linewidth=2.5,
                            color=color, linestyle=linestyle,
                            marker=marker, markevery=marker_frequency,
                            markersize=8, markerfacecolor='white',
                            markeredgewidth=1.5, markeredgecolor=color)

            ax.set_title('Rudder Control Analysis\n(Higher peaks = More abrupt maneuvers)',
                         fontsize=16, pad=20, fontweight='bold')
            ax.set_xlabel('Time (s)', fontsize=14)
            ax.set_ylabel('Normalized Variation', fontsize=14)
            ax.set_ylim(0, 1.05)

            # Posicionar a legenda no canto superior direito
            legend = ax.legend(fontsize=12, loc='upper right', framealpha=0.9,
                               fancybox=True, shadow=True, ncol=1)

            # Adicionar grade com estilo mais suave
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

            # Definir limites do eixo x para melhor visualização
            ax.set_xlim(0, 100)

            # Adicionar ticks mais frequentes no eixo x
            ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))

            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # Página 4: Análise da Vela
            fig, ax = plt.subplots(figsize=(12, 8))

            for method, df in dataframes.items():
                color = method_colors.get(method, None)
                linestyle = method_styles.get(method, '-')
                marker = method_markers.get(method, 'o')

                # Calcular variações e normalizar
                if len(df) > 1:  # Verificar se há dados suficientes
                    boom_variations = np.abs(
                        calculate_variations(df['boom_angle']))
                    # Normaliza pela variação máxima possível
                    boom_variations = boom_variations / 90.0

                    # Usar o mesmo tamanho de array para x e y
                    time_scaled = df['scaled_time'].iloc[1:]
                    if len(time_scaled) > len(boom_variations):
                        time_scaled = time_scaled[:len(
                            boom_variations)]
                    elif len(boom_variations) > len(time_scaled):
                        boom_variations = boom_variations[:len(
                            time_scaled)]

                    # Usar marcadores apenas em alguns pontos para não sobrecarregar o gráfico
                    marker_frequency = max(1, len(time_scaled) // 10)

                    ax.plot(time_scaled, boom_variations,
                            label=method, alpha=0.9, linewidth=2.5,
                            color=color, linestyle=linestyle,
                            marker=marker, markevery=marker_frequency,
                            markersize=8, markerfacecolor='white',
                            markeredgewidth=1.5, markeredgecolor=color)

            ax.set_title('Sail Control Analysis\n(Higher peaks = More abrupt maneuvers)',
                         fontsize=16, pad=20, fontweight='bold')
            ax.set_xlabel('Time (s)', fontsize=14)
            ax.set_ylabel('Normalized Variation', fontsize=14)
            ax.set_ylim(0, 1.05)

            # Posicionar a legenda no canto superior direito
            legend = ax.legend(fontsize=12, loc='upper right', framealpha=0.9,
                               fancybox=True, shadow=True, ncol=1)

            # Adicionar grade com estilo mais suave
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

            # Definir limites do eixo x para melhor visualização
            ax.set_xlim(0, 100)

            # Adicionar ticks mais frequentes no eixo x
            ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))

            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # Página 5: Ângulo da Vela em Relação ao Vento Aparente
            fig, ax = plt.subplots(figsize=(12, 8))

            for method, df in dataframes.items():
                color = method_colors.get(method, None)
                linestyle = method_styles.get(method, '-')
                marker = method_markers.get(method, 'o')

                # Calcular ângulo em relação ao vento aparente
                sail_to_wind = np.abs(
                    df['boom_angle'] - df['apparent_wind_angle'])

                # Usar marcadores apenas em alguns pontos para não sobrecarregar o gráfico
                marker_frequency = max(1, len(df) // 10)

                ax.plot(df['scaled_time'], sail_to_wind,
                        label=method, alpha=0.9, linewidth=2.5,
                        color=color, linestyle=linestyle,
                        marker=marker, markevery=marker_frequency,
                        markersize=8, markerfacecolor='white',
                        markeredgewidth=1.5, markeredgecolor=color)

            # Linha de referência para ângulo ótimo
            ax.axhline(y=30, color='darkred', linestyle='--', linewidth=2.5,
                       label='Optimal Upwind Angle (30°)')

            ax.set_title('Sail-to-Apparent-Wind Angle Analysis\n(Closer to optimal = Better efficiency)',
                         fontsize=16, pad=20, fontweight='bold')
            ax.set_xlabel('Time (s)', fontsize=14)
            ax.set_ylabel('Angle (degrees)', fontsize=14)

            # Posicionar a legenda no canto superior direito
            legend = ax.legend(fontsize=12, loc='upper right', framealpha=0.9,
                               fancybox=True, shadow=True, ncol=1)

            # Adicionar grade com estilo mais suave
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

            # Definir limites do eixo x para melhor visualização
            ax.set_xlim(0, 100)

            # Adicionar ticks mais frequentes no eixo x
            ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))

            # Definir limites do eixo y para melhor visualização
            y_max = max([np.abs(df['boom_angle'] - df['apparent_wind_angle']).max()
                        for df in dataframes.values()]) * 1.1
            # Limitar a 300 graus para evitar outliers
            ax.set_ylim(0, min(y_max, 300))

            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # Página 6: Velocidade vs Ângulo da Vela
            # Usar uma figura maior para este gráfico específico
            fig, ax = plt.subplots(figsize=(12, 9))

            # Coletar todos os pontos para determinar os limites adequados
            all_sail_to_wind = []
            all_velocities = []

            # Primeiro passo: coletar todos os dados para determinar limites adequados
            for method, df in dataframes.items():
                # Calcular ângulo em relação ao vento aparente
                sail_to_wind = np.abs(
                    df['boom_angle'] - df['apparent_wind_angle'])
                # Filtrar valores extremos
                mask = (sail_to_wind <= 300) & (df['surge_velocity'] <= 5)

                if sum(mask) > 0:
                    all_sail_to_wind.extend(sail_to_wind[mask].tolist())
                    all_velocities.extend(df['surge_velocity'][mask].tolist())

            # Determinar limites adequados
            if all_sail_to_wind and all_velocities:
                x_min = max(0, min(all_sail_to_wind) - 10)
                x_max = min(300, max(all_sail_to_wind) + 10)
                y_min = max(0, min(all_velocities) - 0.2)
                y_max = min(5, max(all_velocities) + 0.2)
            else:
                x_min, x_max = 0, 300
                y_min, y_max = 0, 5

            # Segundo passo: plotar os dados com os limites adequados
            for method, df in dataframes.items():
                color = method_colors.get(method, None)
                marker = method_markers.get(method, 'o')

                # Calcular ângulo em relação ao vento aparente
                sail_to_wind = np.abs(
                    df['boom_angle'] - df['apparent_wind_angle'])

                # Filtrar valores extremos
                mask = (sail_to_wind <= 300) & (df['surge_velocity'] <= 5)

                if sum(mask) > 0:  # Verificar se há dados após a filtragem
                    ax.scatter(sail_to_wind[mask], df['surge_velocity'][mask],
                               alpha=0.8, label=method, s=100, color=color,
                               marker=marker, edgecolor='white', linewidth=1.5,
                               zorder=5)  # Aumentar zorder para garantir que os pontos fiquem acima da grade

            # Linha de referência para ângulo ótimo
            ax.axvline(x=30, color='darkred', linestyle='--', linewidth=2.5,
                       label='Optimal Upwind Angle', zorder=4)

            # Centralizar o título e adicionar espaço extra
            fig.suptitle('Velocity vs Sail-to-Wind Angle',
                         fontsize=16, fontweight='bold', y=0.98)
            # Remover o título do eixo para evitar duplicação
            ax.set_title('')

            ax.set_xlabel('Sail-to-Wind Angle (degrees)', fontsize=14)
            ax.set_ylabel('Velocity (m/s)', fontsize=14)

            # Posicionar a legenda fora do gráfico para evitar sobreposição com os pontos
            legend = ax.legend(fontsize=12, loc='upper right',
                               bbox_to_anchor=(1.15, 1), framealpha=0.9,
                               fancybox=True, shadow=True, ncol=1)

            # Adicionar grade com estilo mais suave
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

            # Definir limites dos eixos para melhor visualização
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)

            # Adicionar ticks mais frequentes no eixo x
            ax.xaxis.set_major_locator(mticker.MultipleLocator(30))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(10))

            # Adicionar ticks mais frequentes no eixo y
            ax.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
            ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))

            plt.tight_layout()
            # Usar um padding maior para garantir que a legenda não seja cortada
            pdf.savefig(fig, bbox_inches='tight', pad_inches=0.3)
            plt.close(fig)

        print(
            f"\nComparison analysis saved to: {os.path.join(current_dir, 'trajectory_comparison.pdf')}")

    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    analyze_trajectories()
