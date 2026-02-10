import os  # >>> SVV2026 ADD: needed for output folder creation
import math
import numpy as np
import numpy.matlib as matlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from typing import Union


class Assembly:
    def __init__(self, input: dict[str, Union[int, float]]) -> None:
        '''Initializes the Assembly class
        INPUTS:
            input: dict -> dictionary containing the input data
        OUTPUTS:
            None
        '''
        
        # Read user input dictionary
        self.input = input

        # Transform Young's modulus input in GPa to MPa
        for material in self.input['mat']: material['E'] *= 10**3

        # Initialise output
        self.output = {'name': self.input['name']}

    def plot_input(self, show: bool = True, save: bool = False) -> None:
        '''Plot the input data
        INPUTS:
            show: bool -> show the plot
            save: bool -> save the plot
        OUTPUTS:
            None
        '''

        # Check the provided input
        # --------------------------------------------------------------------------
        if 'parts' in self.input.keys() is False:
            raise ('Error: self.input.parts has not been specified by user')

        # Display the structure for the user to check it visually
        # --------------------------------------------------------------------------
        # Plot the parts
        for ix in range(len(self.input['parts'][0, :])):
            plt.plot(self.input['points'][0, self.input['parts'][:, ix]-1],
                     self.input['points'][1, self.input['parts'][:, ix]-1], 'k-', marker='o', linewidth=2, markersize=12)

        # Plot the points
        plt.plot(self.input['points'][0, :], self.input['points']
                    [1, :], 'or', linewidth=4, markersize=10)
        
        # Format the axes of the plot
        plt.xlim([min(self.input['points'][0, :])-0.5, max(self.input['points'][0, :])+0.5])
        plt.ylim([min(self.input['points'][1, :])-0.5, max(self.input['points'][1, :])+0.5])

        # Optionally, save and show figure
        if save:
            plt.savefig('mesh_1.png')
        if show:
            plt.show()

    def global_stiffness_matrix(self) -> None:
        '''Initialize the global stiffness matrix. Each node has 3 degrees of freedom: u,v, and theta
        INPUTS:
            None
        OUTPUTS:
            None
        '''
        # --------------------------------------------------------------------------
        
        self.mesh['K'] = np.zeros((3 * self.mesh['nNodes'], 3 * self.mesh['nNodes']))
        for ix in range(len(self.input['parts'][0, :])):
            # Assemlbe the global stiffness matrix
            for jx in self.mesh['part'][ix]['elementNumbers']:
                # Bounds
                lb1 = 3 * (self.mesh['element'][jx - 1]['nodeNumber1'] - 1) + 1
                lb2 = 3 * self.mesh['element'][jx - 1]['nodeNumber1']
                ub1 = 3 * (self.mesh['element'][jx - 1]['nodeNumber2'] - 1) + 1
                ub2 = 3 * self.mesh['element'][jx - 1]['nodeNumber2']
                bounds = np.concatenate(
                    (np.arange(lb1, lb2 + 1), np.arange(ub1, ub2 + 1))) - 1
                # Assemble
                self.mesh['K'][np.ix_(bounds, bounds)] = self.mesh['K'][np.ix_(
                    bounds, bounds)] + self.mesh['element'][jx - 1]['K']

    def global_thermal_load_vector(self) -> None:
        '''Create global thermal load vector
        INPUTS:
            None
        OUTPUTS:
            None
        '''
        # --------------------------------------------------------------------------

        self.output['Q'] = np.zeros((np.shape(self.mesh['K'])[0], 1))
        for ix in range(len(self.input['parts'][0, :])):
            # Assemlbe the thermal load vector
            for jx in self.mesh['part'][ix]['elementNumbers']:
                # Bounds
                lb1 = 3 * (self.mesh['element'][jx - 1]['nodeNumber1'] - 1) + 1
                lb2 = 3 * self.mesh['element'][jx - 1]['nodeNumber1']
                ub1 = 3 * (self.mesh['element'][jx - 1]['nodeNumber2'] - 1) + 1
                ub2 = 3 * self.mesh['element'][jx - 1]['nodeNumber2']
                bounds = np.concatenate(
                    (np.arange(lb1, lb2 + 1), np.arange(ub1, ub2 + 1))) - 1
                # Assemble
                self.output['Q'][bounds] = self.output['Q'][bounds] + self.mesh['element'][jx - 1]['Q']

    def global_mass_matrix(self) -> None:
        '''Initialize the global mass matrix
        INPUTS:
            None
        OUTPUTS:
            None
        '''
        # --------------------------------------------------------------------------
        
        self.mesh['m'] = np.zeros((3 * self.mesh['nNodes'], 3 * self.mesh['nNodes']))
        for ix in range(len(self.input['parts'][0, :])):
            # Assemble the global stiffness matrix
            for jx in self.mesh['part'][ix]['elementNumbers']:
                # Bounds
                lb1 = 3 * (self.mesh['element'][jx - 1]['nodeNumber1'] - 1) + 1
                lb2 = 3 * self.mesh['element'][jx - 1]['nodeNumber1']
                ub1 = 3 * (self.mesh['element'][jx - 1]['nodeNumber2'] - 1) + 1
                ub2 = 3 * self.mesh['element'][jx - 1]['nodeNumber2']
                bounds = np.concatenate((np.arange(lb1, lb2 + 1), np.arange(ub1, ub2 + 1))) - 1
                # Assemble
                self.mesh['m'][np.ix_(bounds, bounds)] = \
                    self.mesh['m'][np.ix_(bounds, bounds)] + self.mesh['element'][jx - 1]['m']

    def loads_bc(self) -> None:
        '''Applying Loads and Boundary Conditions
        INPUTS:
            None
        OUTPUTS:
            None
        '''
        # --------------------------------------------------------------------------
        
        # Assemble the loading vector
        # Applied loads
        self.output['P'] = np.zeros((np.shape(self.mesh['K'])[0], 1))
        self.output['P'][:max((self.input['points']).shape) * 3] = self.input['P']

        # Displacements of entire system
        self.output['U'] = np.zeros((np.shape(self.mesh['K'])[0], 1))

        # Reaction forces of entire system
        self.output['R'] = np.zeros((np.shape(self.mesh['K'])[0], 1))

        # Reduce the amount of degrees of freedom if rod element is selected
        # --------------------------------------------------------------------------
        if np.all(self.input['type'] == 1):
            # Nothing happens
            pass
        else:
            # Find the indices of the remaining DOFs
            remainDF = np.nonzero(matlib.repmat(
                [1, 1, 0], 1, int(max(self.mesh['K'].shape) / 3)))[1]
            remainBC = np.nonzero(matlib.repmat(
                [1, 1, 0], 1, int(max(self.input['bc'].shape) / 3)))[1]
            # Reduce vector with boundary conditions
            self.input['bc'] = self.input['bc'][remainBC]
            # Reduce stiffness and mass matrices
            self.mesh['K'] = self.mesh['K'][np.ix_(remainDF, remainDF)]
            self.mesh['m'] = self.mesh['m'][np.ix_(remainDF, remainDF)]
            # Reduce displacement, load, thermal load and reaction force vectors
            self.output['U'] = self.output['U'][remainDF]
            self.output['P'] = self.output['P'][remainDF]
            self.output['Q'] = self.output['Q'][remainDF]
            self.output['R'] = self.output['R'][remainDF]

        # Remove blocked degrees of freedom
        # --------------------------------------------------------------------------
        # Active degrees of freedom
        # 1 means d.o.f. is restrained, 0 means d.o.f. is free
        activeDF = np.ones((np.shape(self.mesh['K'])[0]))
        # Find the clamped nodes
        inactiveDF = np.nonzero(self.input['bc'])[0]
        # Inactive degrees of freedom
        activeDF[inactiveDF] = 0
        inactiveDF = np.ones((np.shape(self.mesh['K'])[0])) - activeDF
        # Convert to zeros and ones to indices
        activeDF = np.nonzero(activeDF)[0]
        inactiveDF = np.nonzero(inactiveDF)[0]

        # Reduced stiffness matrices
        Kr = self.mesh['K'][np.ix_(activeDF, activeDF)]
        Ksr = self.mesh['K'][np.ix_(inactiveDF, activeDF)]
        # Reduced load vectors
        Pr = self.output['P'][activeDF]
        Ps = self.output['P'][inactiveDF]
        Qr = self.output['Q'][activeDF]
        Qs = self.output['Q'][inactiveDF]
        # Reduced mass matrix
        mr = self.mesh['m'][np.ix_(activeDF, activeDF)]

        # Return mesh as output
        self.output['Kr'] = Kr
        self.output['Ksr'] = Ksr
        self.output['Pr'] = Pr
        self.output['Ps'] = Ps
        self.output['Qr'] = Qr
        self.output['Qs'] = Qs
        self.output['mr'] = mr

        # Active and inactive degrees of freedom
        self.output['activeDF'] = activeDF
        self.output['inactiveDF'] = inactiveDF

        # Store a reference to the mesh in the output dictionary for ease of access
        self.output['mesh'] = self.mesh

    def plot_output(self, color: str = 'red', show: bool = True) -> None:
        '''Plot output
        INPUTS:
            color: str -> color of the plot
            show: bool -> show the plot
        OUTPUTS:
            None
        '''
        # TODO: improve plots to ease comparison, etc.
        # --------------------------------------------------------------------------

        if np.all(self.input['type'] == 1):
            # Reshape 3 displacements per node
            locDisp3D = self.output['U'].reshape(3, self.mesh['nNodes'], order='F')
        else:
            # Reshape 2 displacements per node
            locDisp3D = self.output['U'].reshape(2, self.mesh['nNodes'], order='F')

        # 2D locations of the displaced nodes
        locDisp = self.mesh['nodes'] + self.input['plot_scale']*locDisp3D[0:2, :]
        
        # Plot elements
        for ix in range(max(self.input['parts'][0, :].shape)):
            plt.plot(self.input['points'][0, self.input['parts'][:, ix]-1], self.input['points'][1, self.input['parts'][:, ix]-1],
                    '0.8', linewidth=2)

        # Plot original nodes
        plt.plot(self.mesh['nodes'][0, :], self.mesh['nodes'][1, :], 'o', '0.8',
                linewidth=2, markerfacecolor='None', markersize=5)
        
        # Plot displaced nodes
        plt.plot(locDisp[0, :], locDisp[1, :], 'or', linewidth=2,
                markerfacecolor='None', markersize=5, color=color)
        
        # Set horizontal axis limits
        x_min = min(min(self.input['points'][0, :]), min(locDisp[0, :]))
        x_max = max(max(self.input['points'][0, :]), max(locDisp[0, :]))
        horizontal_span = x_max - x_min
        plt.xlim([
            x_min - horizontal_span*0.05,
            x_max + horizontal_span*0.05
        ])

        # Set vertical axis limits
        y_min = min(min(self.input['points'][1, :]), min(locDisp[1, :]))
        y_max = max(max(self.input['points'][1, :]), max(locDisp[1, :]))
        vertical_span = y_max - y_min
        plt.ylim([
            y_min - vertical_span*0.05,
            y_max + vertical_span*0.05,
        ])

        # Set axis labels
        plt.xticks(np.linspace(x_min, x_max, 5))
        plt.yticks(np.linspace(y_min, y_max, 5))
        
        # Vertical axis label decimal places
        scaled_displacements_x, scaled_displacements_y = abs(self.input['plot_scale']*locDisp3D[0:2, :])
        defmin_x = min(scaled_displacements_x[scaled_displacements_x > 0]) if not all(np.isclose(scaled_displacements_x, 0)) else 1
        defmin_y = min(scaled_displacements_y[scaled_displacements_y > 0]) if not all(np.isclose(scaled_displacements_y, 0)) else 1
        order_of_magnitude = lambda n: math.floor(math.log(n, 10))
        decimals_required = lambda n: abs(order_of_magnitude(n)) + 2 if order_of_magnitude(n) < 0 else 0
        plt.gca().xaxis.set_major_formatter(
            FormatStrFormatter(f'%.{decimals_required(defmin_x)}f')
        )
        plt.gca().yaxis.set_major_formatter(
            FormatStrFormatter(f'%.{decimals_required(defmin_y)}f')
        )
        
        # Grid
        plt.grid(True)

        # Resize
        plt.tight_layout()


        if show:
            plt.show()

    def save_output(self) -> None:
        '''Save output
        INPUTS:
            None
        OUTPUTS:
            None
        '''
        # >>> SVV2026 ADD: basic output export (CSV + plot)

        out = self.output
        name = out.get('name', 'MechRes2D')
        out_dir = f"{name}_results"
        os.makedirs(out_dir, exist_ok=True)

        # Decide DOF layout
        dofs_per_node = 3 if np.all(self.input['type'] == 1) else 2

        # Save nodal displacements
        U = out['U'].reshape(dofs_per_node, self.mesh['nNodes'], order='F').T
        if dofs_per_node == 3:
            header = "node,ux,uy,theta"
        else:
            header = "node,ux,uy"
        data = np.column_stack((np.arange(1, self.mesh['nNodes'] + 1), U))
        np.savetxt(os.path.join(out_dir, "nodal_displacements.csv"),
                   data, delimiter=",", header=header, comments="")

        # Save reactions
        R = out['R'].reshape(dofs_per_node, self.mesh['nNodes'], order='F').T
        if dofs_per_node == 3:
            headerR = "node,Rx,Ry,M"
        else:
            headerR = "node,Rx,Ry"
        dataR = np.column_stack((np.arange(1, self.mesh['nNodes'] + 1), R))
        np.savetxt(os.path.join(out_dir, "nodal_reactions.csv"),
                   dataR, delimiter=",", header=headerR, comments="")

        # Save eigenfrequencies
        if 'eigenfrequencies' in out:
            np.savetxt(os.path.join(out_dir, "eigenfrequencies_Hz.csv"),
                       np.array(out['eigenfrequencies']).reshape(-1, 1),
                       delimiter=",", header="f_Hz", comments="")

        # Save element strain/stress if computed
        if ('element_strain' in out) and ('element_stress' in out):
            nE = self.mesh['nElements']
            elem_table = np.zeros((nE, 6), dtype=float)
            # cols: element,node1,node2,length,strain,stress
            for i in range(nE):
                e = self.mesh['element'][i]
                elem_table[i, 0] = i + 1
                elem_table[i, 1] = e['nodeNumber1']
                elem_table[i, 2] = e['nodeNumber2']
                elem_table[i, 3] = e['length']
                elem_table[i, 4] = out['element_strain'][i, 0]
                elem_table[i, 5] = out['element_stress'][i, 0]
            np.savetxt(os.path.join(out_dir, "element_strain_stress.csv"),
                       elem_table, delimiter=",",
                       header="element,node1,node2,length_mm,strain,stress_MPa",
                       comments="")

        # Save displaced-structure plot
        plt.figure()
        self.plot_output(show=False)
        plt.savefig(os.path.join(out_dir, "displaced_structure.png"), dpi=300)
        plt.close()
