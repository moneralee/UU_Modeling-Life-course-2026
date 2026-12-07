# libraries
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import seaborn as sns
#import umap
import os
os.makedirs("output", exist_ok=True)

##############
# PARAMETERS #
##############
# ODE parameters
prod=0.01
decay=0.001
Ksat=5
n=2
timeSimulation=5000.1

#############
# FUNCTIONS #
#############
def ODEgeneRegulatoryNetwork(a,t,parameters): 
    """Calculate the rate of change of outputC in an AND-gated network.

    Args:
        a: State vector, with the current outputC concentration at index 0.
        t: Time value supplied by odeint; unused because the model is autonomous.
        parameters: Dictionary with prod, decay, Ksat, n, variableA, and variableB.

    Returns:
        The scalar time derivative of outputC.
    """
    prod=parameters['prod']
    decay=parameters['decay']
    Ksat=parameters['Ksat']
    variableA=parameters['variableA']
    variableB=parameters['variableB']
    n=parameters['n']
    outputC=a[0]
    doutputC=prod*variableA**n/(Ksat**n+variableA**n)*variableB**n/(Ksat**n+variableB**n)-decay*outputC  #Question1: AND gate. Modify this line for other logic gates
    return(doutputC)

def ODEBooleanPlot(ode_output, bool_output):
    """Plot the ODE and Boolean model outputs side by side.

    Args:
        ode_output: 2D array of steady-state concentrations from the ODE model.
        bool_output: 2D array of Boolean gate results.

    Returns:
        None. Displays the plots and saves them to the output directory.
    """
    # Plot results side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ODE output
    sns.heatmap(np.flipud(ode_output), ax=axes[0], xticklabels=20, yticklabels=20, cmap="viridis")
    axes[0].set_xlabel('variableB')
    axes[0].set_ylabel('variableA')
    axes[0].set_title('outputC steady-state concentration')
    axes[0].set_yticks(np.linspace(0, 10, 6))
    axes[0].set_yticklabels([str(int(x)) for x in np.linspace(10, 0, 6)])

    # Boolean output
    sns.heatmap(np.flipud(bool_output), ax=axes[1], xticklabels=[0, 1], yticklabels=[1, 0], cmap="viridis")
    axes[1].set_xlabel('variableB (Boolean)')
    axes[1].set_ylabel('variableA (Boolean)')
    axes[1].set_title('Boolean gate output')
    axes[1].set_yticks([0.5, 1.5])
    axes[1].set_yticklabels(['1', '0'])
    plt.savefig("output/0-circuits-logical-gates.png", dpi=300, bbox_inches='tight')
    plt.tight_layout()
    plt.show()

# Main function to run the ODE model and Boolean model
def main():
    # Boolean model
    explorationvalue=2 # a Boolean model assumes there is only 2 possible states: 0 or 1
    bool_output = np.zeros((explorationvalue, explorationvalue)) # 4 possible states for two nodes, A and B
    for variableA in range(0, explorationvalue):
        for variableB in range(0, explorationvalue):
            bool_output[variableA, variableB] = variableA and variableB #AND #Tip: Change this in Question1
    
    # ODE model 
    explorationvalue = 11 # an ODE model allows us to explore more values than a Boolean model
    ode_output = np.zeros((explorationvalue, explorationvalue))
    for variableA in range(0, explorationvalue):
        for variableB in range(0, explorationvalue):
            parameters = {'prod': 0.01, 'decay': 0.001,'Ksat': 4, 'n': 2,'variableA':variableA,'variableB':variableB} # prod, decay, Ksat, n, and initial values for A and B
            cells = odeint(ODEgeneRegulatoryNetwork, 0, np.arange(0, 1000.1 , 0.1), args=(parameters,))  # built-in function to simulate ODEs
            ode_output[variableA, variableB] = cells[-1, 0]

    ODEBooleanPlot(ode_output, bool_output) # Function to visualize the ODE and Boolean solutions
    
##################
# EXECUTION CODE #
##################

if __name__ == "__main__":
    main()