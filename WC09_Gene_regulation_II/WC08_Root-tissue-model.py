# Installed modules
import numpy as np
import os
import json
import matplotlib.pyplot as plt
from scipy.integrate import odeint
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
from WC08Cell import * # Class Cell is defined in WC08Cell.py (check to see attributes and methods)
from WC08Tissue import * # Class Tissue is in WC08Tissue.py (check to see attributes and methods)

##############
# PARAMETERS #
##############
totaltime=48 #hours
dt=0.5
time_steps = int(totaltime / dt)
time_visualization = 8 # defines as 8 (every 4 horus) in case the model runs very slowly
# Auxin parameters
auxinSource=0.5 # auxin influx from the top vascular cells (shoot-derived auxin)
PAT= 0.05 # Polar auxin transport rate
passiveTransport=PAT/10 # Passive auxin transport rate
auxinDecay=passiveTransport/100 
auxininput=0 # 0, 400 or 2000

# Root Network
decayrate=0.5
h=50

#############
# FUNCTIONS #
#############
# Let's combine the functions to simulate the growth of the tissue, and the formation of the FGF gradient
def simulate_development(time_steps, initial_state=None, save_path='output/final_tissue_state.json', auxininput=0):
    # Load a prior tissue state or create a new tissue.
    if initial_state is not None:
        tissue = Tissue.load_state(initial_state)
    else:
        tissue = Tissue()
        tissue.initialize_regular_tissue()
    #tissue.visualize(gene1='SCR', gene2='JKD', gene3='SHR', gene4='WOX5',t=0)
    for t in range(time_steps):
        tissue.update_networks(dt=dt,auxininput=auxininput)
        tissue.Auxin_Active_transport(PAT)
        tissue.Auxin_Passive_Transport(passiveTransport)
        tissue.Auxin_Source_Decay(auxinSource,auxinDecay)
        if t % time_visualization == 0:
            tissue.visualize(gene1='ARF10', gene2='ARF5', gene3='MGP', gene4='WOX5',t=t, dt=dt, auxininput=auxininput)

    #tissue.save_state(save_path)
    #return tissue
def main():
    simulate_development(time_steps, initial_state="initial_tissue_state.json", auxininput=auxininput)

##################
# EXECUTION CODE #
##################

if __name__ == "__main__":
    # with cProfile.Profile() as pr:
        main()