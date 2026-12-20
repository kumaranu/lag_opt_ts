import numpy as np
import matplotlib.pyplot as plt
from .energy_and_grad import get_e_and_e_grad, grid_gen
import imageio


def plot_multiple_path_es(n,
                          file_name='all_path_e.txt',
                          dist_file_name='path_dists.txt',
                          output_dir=None,
                          energy_unit='eV'):
    # load the text file
    with open(file_name, 'r') as f:
        lines = f.readlines()
    with open(dist_file_name, 'r') as f:
        dist_lines = f.readlines()
    data = []
    dists_data = []
    for i in range(0, len(lines), n):
        row = lines[i].strip().split()
        values = [float(val) for val in row]  # convert the values to floats
        data.append(values)

        dists_row = dist_lines[i].strip().split()
        dists_values = [float(val) for val in dists_row]
        dists_data.append(dists_values)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (values, dists_values) in enumerate(zip(data, dists_data)):
        plt.plot(dists_values,
                 values[1:],
                 label=f'Iteration {i * n}',
                 marker='o',
                 markerfacecolor='yellow',
                 markersize=0.75,
                 linewidth=0.4
                 )
    ax.set_xlabel('Lagrangian path distance from reactant')
    ax.set_ylabel(f'Energy ({energy_unit})')
    # ax.set_title('Lagrangian path optimization energy profiles')
    ax.legend()

    # Save the figure to a file
    plt.savefig(output_dir + '/lag_paths.png', dpi=300)

    # Show the plot
    # plt.show()


def plot_contour(x_min=None, x_max=None, y_min=None, y_max=None, delta=None,
                 opt_path=None, path_e=None, calc_type=1, model_software='mace_model',
                 output_file=None):
    """
    This function plots a contour map of the energy surface and overlays a path taken by an optimization algorithm.

    Parameters:
    x_min (float): minimum value of the x-axis
    x_max (float): maximum value of the x-axis
    y_min (float): minimum value of the y-axis
    y_max (float): maximum value of the y-axis
    delta (float): interval between points on the grid
    opt_path (list or array-like): an array or list containing the points visited by the optimization algorithm
    calc_type (int): the type of calculation to be performed (0 for quantum mechanical, 1 for classical)
    atomic_symbols (list): a list of atomic symbols corresponding to the atoms in the molecule
    output_file (str or pathlib.Path, optional): Save the plot before displaying it.

    Returns:
    None
    """
    if calc_type == 0:
        # Get the energies for all the points on the optimization path and plot the path
        energy_unit = 'kcal/mol' if model_software == 'rdkit' else 'eV'
        plot_path_e(path_e, energy_scale=1.0, y_label=f'Energy ({energy_unit})',
                    plot_title=f'Energy ({energy_unit}) vs iterations', output_file=output_file)
    elif calc_type == 1:
        # Generate a grid of points over the x and y range and calculate the energies at each point
        x, y = grid_gen(x_min, x_max, y_min, y_max, delta)
        x_y_pairs = np.transpose(np.vstack((x.flatten(), y.flatten())))
        z_list, _ = get_e_and_e_grad(x_y_pairs, calc_type=calc_type)
        z = np.reshape(z_list, x.shape)

        # Set the contour levels for the plot
        type1 = np.linspace(np.min(z), np.max(z)/9, 25, endpoint=False)
        type2 = np.linspace(np.max(z)/9, np.max(z)/2, 3, endpoint=False)
        type3 = np.linspace(np.max(z)/2, np.max(z), 1, endpoint=False)
        contour_levels = np.hstack((type1, type2, type3))

        # Create the contour plot
        origin = 'lower'
        fig2, ax2 = plt.subplots(constrained_layout=True)
        cs3 = ax2.contourf(x,
                           y,
                           z,
                           contour_levels,
                           cmap='viridis',
                           origin=origin,
                           extend='both')
        cs3.cmap.set_under('yellow')
        cs3.cmap.set_over('cyan')
        fig2.colorbar(cs3)

        cs4 = ax2.contour(x,
                          y,
                          z,
                          contour_levels,
                          colors=('k',),
                          linewidths=(1,),
                          linestyles='solid',
                          origin=origin)
        ax2.clabel(cs4,
                   fmt='%2.1f',
                   colors='w',
                   fontsize=12)

        # Overlay the optimization path on the plot
        opt_path = np.asarray(opt_path)
        ax2.plot(opt_path[:, 0],
                 opt_path[:, 1],
                 '-o',
                 color='brown',
                 markerfacecolor='yellow',
                 markersize=8,
                 linewidth=3)

        if output_file is not None:
            fig2.savefig(output_file)
        plt.show()


def mol_projection(initial_geometry, final_geometry):
    # Compute the centroids
    initial_centroid = np.mean(initial_geometry, axis=0)
    final_centroid = np.mean(final_geometry, axis=0)

    # Subtract the centroids
    initial_geometry -= initial_centroid
    final_geometry -= final_centroid

    # Compute the covariance matrix
    covariance_matrix = np.cov(np.vstack([initial_geometry, final_geometry]).T)

    # Compute the eigenvectors and eigenvalues
    eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)

    # Sort the eigenvectors in descending order of their corresponding eigenvalues
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]

    # Take the first two eigenvectors as the basis for the 2D projection
    projection_matrix = eigenvectors[:, :2]

    # Project the initial and final geometries onto the 2D plane
    projected_initial_geometry = initial_geometry.dot(projection_matrix)
    projected_final_geometry = final_geometry.dot(projection_matrix)

    # Plot the 2D projections
    plt.plot(projected_initial_geometry[:, 0],
             projected_initial_geometry[:, 1],
             label='Initial')
    plt.plot(projected_final_geometry[:, 0],
             projected_final_geometry[:, 1],
             label='Final')
    plt.legend()
    plt.show()


def plot_path_e(path_e, x_label='Iterations', y_label='Energy (kcal/mol)',
                plot_title='Energy (kcal/mol) vs iterations', energy_scale=627.503,
                output_file=None):
    """
    Plots the energy vs iterations graph for a given path.

    Args:
    path_e: list or numpy array containing the energy values for each iteration.
    energy_scale: Multiplier applied to the input energies.
    output_file: Optional path where the plot is saved before display.
    x_label: string representing the label for x-axis. Default is 'Iterations'.
    y_label: string representing the label for y-axis. Default is 'Energy (kcal/mol)'.
    plot_title: string representing the title of the plot. Default is 'Energy (kcal/mol) vs iterations'.

    Returns:
    None
    """
    fig, axs = plt.subplots(2, constrained_layout=True)
    ax1 = axs[0]
    markers_on = np.arange(1, len(path_e), 2)
    ax1.plot(np.arange(len(path_e)), np.asarray(path_e) * energy_scale, '-gD',
             markevery=markers_on, markersize=1)
    ax1.set_xlabel(x_label)
    ax1.set_ylabel(y_label)
    ax1.set_title(plot_title)
    ax2 = axs[1]
    path_e = path_e - np.min(path_e)
    ax2.plot(np.arange(len(path_e)), path_e * energy_scale, '-o',
             color='brown', markerfacecolor='yellow',
             markersize=1)
    ax2.set_xlabel(x_label)
    ax2.set_ylabel(y_label)
    ax2.set_title('Zoomed in version of the plot above')
    if output_file is not None:
        fig.savefig(output_file)
    plt.show()


def plot_gif(data,
             x_min=None,
             x_max=None,
             y_min=None,
             y_max=None,
             delta=None,
             end1=None,
             end2=None,
             frame_frequency=10,
             calc_type=1,
             frames_per_second=1,
             output_dir=None):
    # Create list of images for animation
    images = []
    for i, row in enumerate(np.atleast_2d(data)):
        if i % frame_frequency == 0:
            x, y = grid_gen(x_min,
                            x_max,
                            y_min,
                            y_max,
                            delta)
            x_y_pairs = np.transpose(np.vstack((x.flatten(),
                                                y.flatten())))
            z_list, _ = get_e_and_e_grad(x_y_pairs, calc_type=calc_type)
            z = np.reshape(z_list, x.shape)

            # Set the contour levels for the plot
            type1 = np.linspace(np.min(z), np.max(z)/9, 25, endpoint=False)
            type2 = np.linspace(np.max(z)/9, np.max(z)/2, 3, endpoint=False)
            type3 = np.linspace(np.max(z)/2, np.max(z), 1, endpoint=False)
            contour_levels = np.hstack((type1, type2, type3))

            # Create the contour plot
            origin = 'lower'
            fig, ax = plt.subplots(constrained_layout=True)
            cs = ax.contourf(x,
                             y,
                             z,
                             contour_levels,
                             cmap='viridis',
                             origin=origin,
                             extend='both')
            cs.cmap.set_under('yellow')
            cs.cmap.set_over('cyan')
            fig.colorbar(cs)
            cs4 = ax.contour(x,
                             y,
                             z,
                             contour_levels,
                             colors=('k',),
                             linewidths=(1,),
                             linestyles='solid',
                             origin=origin)
            ax.clabel(cs4,
                      fmt='%2.1f',
                      colors='w',
                      fontsize=8)
            row = np.reshape(row, (int(len(row)/2), 2))
            row = np.vstack((end1, row, end2))
            plt.plot(row[:, 0],
                     row[:, 1],
                     '-o',
                     color='brown',
                     markerfacecolor='yellow',
                     markersize=8,
                     linewidth=3)
            plt.xlabel('R_1')
            plt.ylabel('R_2')
            plt.title(f'Lagrangian optimization step {i+1}')
            fig = plt.gcf()
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            images.append(image)
            plt.clf()
            # close the figure# close the figures
            plt.close(fig)
    # Save images as GIF animation
    imageio.mimsave(output_dir + '/lag_opt_path.gif',
                    images,
                    fps=frames_per_second,
                    loop=1)

