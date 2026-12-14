import numpy as np
import json
import matplotlib.pyplot as plt
from WC08Cell import * # Class Cell is defined in WC08Cell.py (check to see attributes and methods)

class Tissue:
    gene_state_names = (
        'CK', 'ARR1', 'SHY2', 'AUXIAAR', 'ARFR', 'ARF10', 'ARF5', 'XAL1',
        'PLT', 'AUX', 'SCR', 'SHR', 'MIR165', 'PHB', 'JKD', 'MGP', 'WOX5', 'CLE40',
    )

    def __init__(self):
        self.num_cells = 50 # 50 number of cells in each layer
        self.cells = []

    def add_cell(self, cell):
        self.cells.append(cell)

    @classmethod
    def load_state(cls, filepath):
        """Load a tissue saved with save_state for use as a simulation initial condition."""
        with open(filepath, 'r', encoding='utf-8') as state_file:
            state = json.load(state_file)

        tissue = cls()
        tissue.num_cells = state['num_cells']
        for saved_cell in state['cells']:
            cell = Cell(saved_cell['ypos'], saved_cell['layer'], saved_cell['type'])
            cell.auxin = saved_cell['auxin']
            for name, value in zip(cls.gene_state_names, saved_cell['gene_state']):
                setattr(cell, name, value)
            cell.cellState = [getattr(cell, name) for name in cls.gene_state_names]
            tissue.add_cell(cell)
        return tissue

    def get_cell(self, layer, ypos):
        return next((cell for cell in self.cells
                     if cell.layer == layer and cell.ypos == ypos), None)
 
    # some functions to update the tissue properties
    def update_networks(self,dt=0.2,auxininput=0):
        for cell in self.cells:
            cell.update_cell_state(cell.update_network_state(dt=dt,auxininput=auxininput))
            #cell.cell_type_assignment()

    def Auxin_Passive_Transport(self,passiveTransport, dt=0.2):
        # Start by initializing auxinhelper
        for cell in self.cells:
            cell.auxinhelper=cell.auxin

        for cell in self.cells:
            # Solve layer 1 ignore left neighbor, ask if you are border cell top bottom
            if cell.layer==1: # extreme left cell layer
                if cell.ypos==0: #bottom cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer+1, ypos=0) #cell right
                    neighbor3 = self.get_cell(layer=cell.layer+1, ypos=1) #cell aboveright
                    receiveauxin=neighbor1.auxinhelper+neighbor2.auxinhelper+neighbor3.auxinhelper
                    cell.auxinhelper+=((receiveauxin-cell.auxin*3)*passiveTransport)*dt
                elif cell.ypos==self.num_cells-1: #top cells, auxin leaves system
                    neighbor1 = self.get_cell(layer=cell.layer+1, ypos=0) #cell right
                    receiveauxin=neighbor1.auxinhelper
                    cell.auxinhelper+=((-cell.auxin)*passiveTransport)*dt
                else: #cells in between 
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                    neighbor3 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor4 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos+1) #cell aboveright
                    neighbor5 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos-1) #cell belowright
                    receiveauxin=neighbor1.auxinhelper+neighbor2.auxinhelper+neighbor3.auxinhelper+neighbor4.auxinhelper+neighbor5.auxinhelper
                    cell.auxinhelper+=((receiveauxin-cell.auxin*5)*passiveTransport)*dt
            # Solve layer 8 ignore right neighbor, ask if you are border cell top bottom
            elif cell.layer==8: # extreme left cell layer
                if cell.ypos==0: #bottom cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer-1, ypos=0) #cell left
                    neighbor3 = self.get_cell(layer=cell.layer-1, ypos=1) #cell aboveleft
                    receiveauxin=neighbor1.auxinhelper+neighbor2.auxinhelper+neighbor3.auxinhelper
                    cell.auxinhelper+=((receiveauxin-cell.auxin*3)*passiveTransport)*dt
                elif cell.ypos==self.num_cells-1: #top cells, auxin leaves system
                    neighbor1 = self.get_cell(layer=cell.layer-1, ypos=0) #cell left
                    receiveauxin=neighbor1.auxinhelper
                    cell.auxinhelper+=((-cell.auxin)*passiveTransport)*dt
                else: #cells in between 
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                    neighbor3 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor4 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos+1) #cell aboveleft
                    neighbor5 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos-1) #cell belowleft
                    receiveauxin=neighbor1.auxinhelper+neighbor2.auxinhelper+neighbor3.auxinhelper+neighbor4.auxinhelper+neighbor5.auxinhelper
                    cell.auxinhelper+=((receiveauxin-cell.auxin*5)*passiveTransport)*dt
            # Solve rest of laters, only asking if you are top bottom
            else: 
                if cell.ypos==0: #bottom cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor3 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos+1) #cell aboveleft
                    neighbor4 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor5 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos+1) #cell aboveright
                    receiveauxin=neighbor1.auxinhelper+neighbor2.auxinhelper+neighbor3.auxinhelper+neighbor4.auxinhelper+neighbor5.auxinhelper
                    cell.auxinhelper+=((receiveauxin-cell.auxin*5)*passiveTransport)*dt
                elif cell.ypos==self.num_cells-1: #top cells, auxin leaves system
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                    neighbor2 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor3 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor4 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos-1) #cell belowright
                    neighbor5 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos-1) #cell belowleft
                    receiveauxin=neighbor1.auxinhelper+neighbor2.auxinhelper+neighbor3.auxinhelper+neighbor4.auxinhelper+neighbor5.auxinhelper
                    cell.auxinhelper+=((receiveauxin-cell.auxin*5)*passiveTransport)*dt
                else: #cells in between 
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                    neighbor3 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor4 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor5 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos+1) #cell aboveleft
                    neighbor6 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos+1) #cell aboveright
                    neighbor7 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos-1) #cell belowright
                    neighbor8 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos-1) #cell belowleft
                    receiveauxin=neighbor1.auxinhelper+neighbor2.auxinhelper+neighbor3.auxinhelper+neighbor4.auxinhelper+neighbor5.auxinhelper+neighbor6.auxinhelper+neighbor7.auxinhelper+neighbor8.auxinhelper
                    cell.auxinhelper+=((receiveauxin-cell.auxin*8)*passiveTransport)*dt

        # Once transport is completed, auxin is updated 
        for cell in self.cells:
            cell.auxin=cell.auxinhelper
            cell.auxinhelper=0

    def Auxin_Active_transport(self, PAT,dt=0.2):
        # Start by initializing auxinhelper
        for cell in self.cells:
            cell.auxinhelper=cell.auxin

        for cell in self.cells:
            # Solve layer 1 ignore left neighbor, ask if you are border cell top bottom
            if (cell.type==2):
                if cell.ypos==0: # Cell at the bottom
                    if (cell.layer==1):
                        neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                        neighbor2 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                        neighbor3 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos+1) #cell aboveright
                        neighbor1.auxinhelper+=cell.auxin*PAT*dt
                        neighbor2.auxinhelper+=cell.auxin*PAT*dt
                        neighbor3.auxinhelper+=cell.auxin*PAT*dt
                        cell.auxinhelper-=cell.auxin*PAT*3*dt
                    elif (cell.layer==8):
                        neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                        neighbor2 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                        neighbor3 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos+1) #cell aboveleft
                        neighbor1.auxinhelper+=cell.auxin*PAT*dt
                        neighbor2.auxinhelper+=cell.auxin*PAT*dt
                        neighbor3.auxinhelper+=cell.auxin*PAT*dt
                        cell.auxinhelper-=cell.auxin*PAT*3*dt
                    else:                 
                        neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                        neighbor2 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                        neighbor3 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos+1) #cell aboveright
                        neighbor4 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                        neighbor5 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos+1) #cell aboveleft
                        neighbor1.auxinhelper+=cell.auxin*PAT*dt
                        neighbor2.auxinhelper+=cell.auxin*PAT*dt
                        neighbor3.auxinhelper+=cell.auxin*PAT*dt
                        neighbor4.auxinhelper+=cell.auxin*PAT*dt
                        neighbor5.auxinhelper+=cell.auxin*PAT*dt
                        cell.auxinhelper-=cell.auxin*PAT*5*dt
                elif cell.layer==1:
                        neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                        neighbor2 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                        neighbor3 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos+1) #cell aboveright
                        neighbor4 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                        neighbor5 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos-1) #cell belowright
                        neighbor1.auxinhelper+=cell.auxin*PAT*dt
                        neighbor2.auxinhelper+=cell.auxin*PAT*dt
                        neighbor3.auxinhelper+=cell.auxin*PAT*dt
                        neighbor4.auxinhelper+=cell.auxin*PAT*dt
                        neighbor5.auxinhelper+=cell.auxin*PAT*dt
                        cell.auxinhelper-=cell.auxin*PAT*5*dt
                elif cell.layer==8:
                        neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                        neighbor2 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                        neighbor3 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos+1) #cell aboveleft
                        neighbor4 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                        neighbor5 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos-1) #cell belowleft
                        neighbor1.auxinhelper+=cell.auxin*PAT*dt
                        neighbor2.auxinhelper+=cell.auxin*PAT*dt
                        neighbor3.auxinhelper+=cell.auxin*PAT*dt
                        neighbor4.auxinhelper+=cell.auxin*PAT*dt
                        neighbor5.auxinhelper+=cell.auxin*PAT*dt
                        cell.auxinhelper-=cell.auxin*PAT*5*dt   
                else:
                        neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                        neighbor2 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                        neighbor3 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos+1) #cell aboveleft
                        neighbor4 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                        neighbor5 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos-1) #cell belowleft
                        neighbor6 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                        neighbor7 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos+1) #cell aboveright
                        neighbor8 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos-1) #cell belowright
                        neighbor1.auxinhelper+=cell.auxin*PAT*dt
                        neighbor2.auxinhelper+=cell.auxin*PAT*dt
                        neighbor3.auxinhelper+=cell.auxin*PAT*dt
                        neighbor4.auxinhelper+=cell.auxin*PAT*dt
                        neighbor5.auxinhelper+=cell.auxin*PAT*dt
                        neighbor6.auxinhelper+=cell.auxin*PAT*dt
                        neighbor7.auxinhelper+=cell.auxin*PAT*dt
                        neighbor8.auxinhelper+=cell.auxin*PAT*dt
                        cell.auxinhelper-=cell.auxin*PAT*8*dt               
            # Vascular and QC
            elif (cell.layer==4 or cell.layer==5)and (cell.type==4 or cell.type==1): # Central layers, Vasc and QC
                neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                neighbor1.auxinhelper+=cell.auxin*PAT*dt
                cell.auxinhelper-=cell.auxin*PAT*dt
            # Epidermis
            elif ((cell.layer==1 or cell.layer==8) and cell.type==6):
                if cell.ypos!=self.num_cells-1: #Not a top cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                    neighbor1.auxinhelper+=cell.auxin*PAT*dt
                    cell.auxinhelper-=cell.auxin*PAT*dt
                else: 
                    cell.auxinhelper-=cell.auxin*PAT*dt
            # Cortical Left
            elif (cell.layer==2 and cell.type==7):
                if cell.ypos!=self.num_cells-1: #Not a top cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor1.auxinhelper+=cell.auxin*PAT*dt
                    neighbor2.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(1.5)*dt
                else: 
                    neighbor1 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor1.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(0.5)*dt            
            # Cortical Right
            elif (cell.layer==7 and cell.type==7):
                if cell.ypos!=self.num_cells-1: #Not a top cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos+1) #cell above
                    neighbor2 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor1.auxinhelper+=cell.auxin*PAT*dt
                    neighbor2.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(1.5)*dt
                else: 
                    neighbor1 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor1.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(0.5)*dt       
            # Endodermis Left
            elif (cell.layer==3 and (cell.type==3 or cell.type==8)):
                if cell.ypos!=self.num_cells-1: #Not a top cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                    neighbor2 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor1.auxinhelper+=cell.auxin*PAT*dt
                    neighbor2.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(1.5)*dt
                else: 
                    neighbor1 = self.get_cell(layer=cell.layer+1, ypos=cell.ypos) #cell right
                    neighbor1.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(0.5)*dt           
            # Endodermis Right
            elif (cell.layer==6 and (cell.type==3 or cell.type==8)):
                if cell.ypos!=self.num_cells-1: #Not a top cell
                    neighbor1 = self.get_cell(layer=cell.layer, ypos=cell.ypos-1) #cell below
                    neighbor2 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor1.auxinhelper+=cell.auxin*PAT*dt
                    neighbor2.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(1.5)*dt
                else: 
                    neighbor1 = self.get_cell(layer=cell.layer-1, ypos=cell.ypos) #cell left
                    neighbor1.auxinhelper+=cell.auxin*(PAT/2)*dt
                    cell.auxinhelper-=cell.auxin*PAT*(0.5)*dt    
   

        # Once transport is completed, auxin is updated 
        for cell in self.cells:
            cell.auxin=cell.auxinhelper
            cell.auxinhelper=0

    def Auxin_Source_Decay(self, auxinSource,auxinDecay,dt=0.2):
       # auxin influx from shoot, decay in all cells  
        for cell in self.cells:
            if (cell.ypos == (self.num_cells-1) and cell.type==4):
                cell.auxin+=(auxinSource-cell.auxin*auxinDecay)*dt
            else: 
                cell.auxin+=(-cell.auxin*auxinDecay)*dt

    def visualize(self, gene1, gene2, gene3, gene4, t=0, dt=0.2,auxininput=0):
        # visualize cell types, auxin, gene 1:4
        plt.clf()
        grid_names = (
            'cellgrid', 'auxingrid', 'ck', 'arr1', 'shy2', 'auxiaar', 'arfr', 'arf10', 'arf5', 'xal1',
            'plt', 'aux', 'scr', 'shr', 'mir165', 'phb', 'jkd', 'mgp', 'wox5', 'cle40',
        )
        # Rows are positions along the tissue; columns are the eight cell layers.
        grids = {
            name: np.zeros((self.num_cells - 1, 8), dtype=float)
            for name in grid_names
        }
        for cell in self.cells:
            if cell.ypos == self.num_cells - 1:
                continue
            position = (cell.ypos, cell.layer - 1)
            grids['cellgrid'][position] = cell.type
            grids['auxingrid'][position] = cell.auxin+auxininput
            grids[gene1.lower()][position] = getattr(cell, gene1)
            grids[gene2.lower()][position] = getattr(cell, gene2)
            grids[gene3.lower()][position] = getattr(cell, gene3)
            grids[gene4.lower()][position] = getattr(cell, gene4)

        plt.suptitle(f"Auxin treatment: {auxininput} Time step: {t*dt:.1f} hr")
        plt.subplot(1, 7, 1)
        positions = np.arange(grids['auxingrid'].shape[0])
        layer_colors = ('tab:green', 'tab:purple', 'red')
        for layer, color in enumerate(layer_colors, start=1):
            plt.plot(
                grids['auxingrid'][:, layer], positions,
                color=color, label=f'Layer {layer + 1}',
            )
        #plt.xscale('log')
        plt.tick_params(axis='x', labelsize=8)
        plt.xlabel('Auxin levels')
        plt.ylabel('Position')
        plt.axvline(x=200, color='grey', linestyle='--', linewidth=0.5)
        plt.text(250, 28, 'Km=200', ha='center', va='bottom', fontsize=6, color='grey', rotation=90)
        plt.axvline(x=700, color='grey', linestyle='--', linewidth=0.5)
        plt.text(750, 28, 'Km=700', ha='center', va='bottom', fontsize=6, color='grey', rotation=90)
        plt.ylim(-0.7, 49.3)
        plt.title('Auxin by layer')
        plt.legend(fontsize=6)
        
        plt.subplot(1, 7, 2)
        plt.imshow(np.log1p(grids['auxingrid'] + auxininput), cmap='plasma', vmin=0, vmax=np.log1p(500), origin='lower') #in linear map i used vmax 100
        plt.title('Auxin')
        plt.axis('off')

        plt.suptitle(f"Auxin treatment: {auxininput} Time step: {t*dt:.1f} hr")
        plt.subplot(1, 7, 3)
        plt.imshow(grids['cellgrid'], cmap='viridis', vmin=0, vmax=6, origin='lower')
        plt.title('Cells')
        plt.axis('off')

        plt.subplot(1, 7, 4)
        plt.imshow(grids[gene1.lower()], cmap='Purples', vmin=0, vmax=3, origin='lower')
        plt.title(gene1)
        plt.axis('off')

        plt.subplot(1, 7, 5)
        plt.imshow(grids[gene2.lower()], cmap='Purples', vmin=0, vmax=3, origin='lower')
        plt.title(gene2)
        plt.axis('off')
        plt.subplot(1, 7, 6)
        plt.imshow(grids[gene3.lower()], cmap='Purples', vmin=0, vmax=3, origin='lower')
        plt.title(gene3)
        plt.axis('off')
        plt.subplot(1, 7, 7)
        plt.imshow(grids[gene4.lower()], cmap='Purples', vmin=0, vmax=3, origin='lower')
        plt.title(gene4)
        plt.axis('off')
        plt.pause(1) #make it slower if it doesn't show roots
        plt.savefig(f'output/final_grids_run{auxininput}_{t*dt:.1f}.png', bbox_inches='tight', dpi=300)

