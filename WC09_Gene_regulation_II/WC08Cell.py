import numpy as np
from scipy.integrate import odeint

class Cell:
    def __init__(self, ypos, layer, type):
        # Node states default to zero but can be supplied when creating a network.
        self.ypos = ypos
        self.layer = layer # 1 Epid Left, 2 Cortical Left, 3 Endodermis Left, 4 Vascular Left, 5 Vascular Right, 6 Endodermis Right, 7 Cortical right, 8 Epidermis Right
        self.auxin = 0#np.random.choice([0, 100])
        self.auxinhelper = 0

        if (type==1): # QC
            self.type = type          
            self.CK = 0
            self.ARR1 = 0
            self.SHY2 = 0
            self.AUXIAAR = 0
            self.ARFR = 1
            self.ARF10 = 0
            self.ARF5 = 1
            self.XAL1 = 1
            self.PLT = 1
            self.AUX = 1
            self.SCR = 1
            self.SHR = 1
            self.MIR165 = 1
            self.PHB = 0
            self.JKD = 1
            self.MGP = 0
            self.WOX5 = 1
            self.CLE40 = 0
        elif (type==2): # Columella
            self.type = type          
            self.CK = 1
            self.ARR1 = 1
            self.SHY2 = 0
            self.AUXIAAR = 0
            self.ARFR = 1
            self.ARF10 = 1
            self.ARF5 = 1
            self.XAL1 = 1
            self.PLT = 1
            self.AUX = 1
            self.SCR = 0
            self.SHR = 0
            self.MIR165 = 1
            self.PHB = 0
            self.JKD = 0
            self.MGP = 0
            self.WOX5 = 0
            self.CLE40 = 1
        elif (type==3 or type==8): # Endodermis or CEI
            self.type=type            
            self.CK = 0
            self.ARR1 = 0
            self.SHY2 = 0
            self.AUXIAAR = 0
            self.ARFR = 1
            self.ARF10 = 0
            self.ARF5 = 0
            self.XAL1 = 1
            self.PLT = 1
            self.AUX = 1
            self.SCR = 1
            self.SHR = 1
            self.MIR165 = 1
            self.PHB = 0
            self.JKD = 1
            self.MGP = 1
            self.WOX5 = 0
            self.CLE40 = 0
        elif (type==4): # Vascular 1
            self.type=type            
            self.CK = 0
            self.ARR1 = 0
            self.SHY2 = 0
            self.AUXIAAR = 0
            self.ARFR = 1
            self.ARF10 = 1
            self.ARF5 = 1
            self.XAL1 = 1
            self.PLT = 1
            self.AUX = 1
            self.SCR = 0
            self.SHR = 1
            self.MIR165 = 0
            self.PHB = 1
            self.JKD = 0
            self.MGP = 0
            self.WOX5 = 0
            self.CLE40 = 0
        else: # Epidermis, cortex, TD all zero
            self.type=type            
            self.CK = 0
            self.ARR1 = 0
            self.SHY2 = 0
            self.AUXIAAR = 0
            self.ARFR = 0
            self.ARF10 = 0 
            self.ARF5 = 0
            self.XAL1 = 0
            self.PLT = 0
            self.AUX = 0
            self.SCR = 0
            self.SHR = 0
            self.MIR165 = 0
            self.PHB = 0
            self.JKD = 0
            self.MGP = 0
            self.WOX5 = 0
            self.CLE40 = 0
        self.cell_state =[]
        self.cellState=[self.CK,self.ARR1, self.SHY2,self.AUXIAAR,self.ARFR, self.ARF10, self.ARF5, self.XAL1, self.PLT, self.AUX,
                           self.SCR, self.SHR, self.MIR165, self.PHB, self.JKD, self.MGP, self.WOX5, self.CLE40]
    def root_ode(self, cell_state, t, parameters):
        (CK, ARR1, SHY2, AUXIAAR, ARFR, ARF10, ARF5, XAL1, PLT, AUX,
         SCR, SHR, MIR165, PHB, JKD, MGP, WOX5, CLE40) = cell_state
        decayrate = parameters['decayrate']
        h = parameters['h']
        auxininput=parameters['auxininput']
        AUXIN=parameters['AUXIN']
        # Logical rules
        w_CK = max(min(PHB,1-ARFR),1-SHR)
        w_ARR1 = min(CK,1-SCR)
        w_SHY2 = min(1-AUX,ARR1)
        w_AUXIAAR = 1-AUX
        w_ARFR = 1-AUXIAAR
        w_ARF10 = min(1-AUXIAAR,1-min(JKD,SHR))
        w_ARF5 = min(max(PHB,PLT),1-min(SHR,MGP),1-AUXIAAR,1-SHY2)
        w_XAL1= ARFR
        w_PLT= max(ARF5,XAL1,ARFR,WOX5)
        w_AUX = AUXIN+auxininput
        w_SCR = min(SHR,SCR,JKD)
        w_SHR = SHR
        w_MIR165 = max(1-PHB,min(SCR,SHR,1-ARR1))
        w_PHB = min(max(min(1-ARR1,PLT),PHB),1-MIR165)
        w_JKD = min(1-PHB,SCR,SHR)
        w_MGP = min(1-ARF5,SCR,SHR)
        w_WOX5 = min(1-ARF10,ARF5,1-CLE40)
        w_CLE40 = 1-SHR
        def sigmoid(w_variable,h):
            a=((-np.exp(0.5*h)+np.exp(-h*(w_variable)))/((1-np.exp(0.5*h))*(1+np.exp(-h*(w_variable-0.5)))))
            return(a)
        # ODE of nodes
        dCK = sigmoid(w_CK,h)-(decayrate*CK)
        dARR1 = sigmoid(w_ARR1,h)-(decayrate*ARR1)
        dSHY2 = sigmoid(w_SHY2,h)-(decayrate*SHY2)
        dAUXIAAR = sigmoid(w_AUXIAAR,h)-(decayrate*AUXIAAR)
        dARFR = sigmoid(w_ARFR,h)-(decayrate*ARFR)
        dARF10 = sigmoid(w_ARF10,h)-(decayrate*ARF10)
        dARF5 = sigmoid(w_ARF5,h)-(decayrate*ARF5)
        dXAL1 = sigmoid(w_XAL1,h)-(decayrate*XAL1)
        dPLT = sigmoid(w_PLT,h)-(decayrate*PLT)
        dAUX = sigmoid(w_AUX,h)-(decayrate*AUX)
        dSCR = sigmoid(w_SCR,h)-(decayrate*SCR)
        dSHR = sigmoid(w_SHR,h)-(decayrate*SHR)
        dMIR165 = sigmoid(w_MIR165,h)-(decayrate*MIR165)
        dPHB = sigmoid(w_PHB,h)-(decayrate*PHB)
        dJKD = sigmoid(w_JKD,h)-(decayrate*JKD)
    # Modify so that auxin quantitatively regulates MGP. These has an indirect positive effect on ARF5. 
        dMGP = sigmoid(w_MGP,h)-(decayrate*MGP)
    # Modify so that auxin represses WOX5 at *very* high levels - most hormones exhibit this dosage dependent effect.
        dWOX5 = sigmoid(w_WOX5,h)-(decayrate*WOX5)
        dCLE40 = sigmoid(w_CLE40,h)-(decayrate*CLE40)

        return(dCK, dARR1, dSHY2, dAUXIAAR, dARFR, dARF10, dARF5, dXAL1, dPLT, dAUX, dSCR, dSHR, dMIR165, dPHB, dJKD, dMGP, dWOX5, dCLE40)
    
    def update_network_state(self,dt=0.2, h=50, decayrate=0.5,auxininput=0):
        steps = np.arange(0, 1, dt)
        parameters = {'h': h, 'decayrate': decayrate, 'AUXIN':self.auxin, 'auxininput': auxininput }#auxingrid[j,i]*(1+auxinTreatment)} # auxin feeds into the network here
        # ODE solver - takes as input the network model, current state, time steps and parameters
        result = odeint(self.root_ode, self.cellState, steps, args=(parameters,)) # we solve the ODEs
        return(result)

    def update_cell_state(self,result):
        # Cell types: 1 QC, 2 Columella, 3 Endodermis, 4 Vascular, 5 TD, 6 Epidermis, 7 Cortex, 8 CEI
        # Initialize each cell layer with a specified number of cells
        if(self.type<5 or self.type==8):
            self.CK = result[-1,0]
            self.ARR1 = result[-1,1]
            self.SHY2 = result[-1,2]
            self.AUXIAAR = result[-1,3]
            self.ARFR = result[-1,4]
            self.ARF10 = result[-1,5]
            self.ARF5 = result[-1,6]
            self.XAL1 = result[-1,7]
            self.PLT = result[-1,8]
            self.AUX = result[-1,9]
            self.SCR = result[-1,10]
            self.SHR = result[-1,11]
            self.MIR165 = result[-1,12]
            self.PHB = result[-1,13]
            self.JKD = result[-1,14]
            self.MGP = result[-1,15]
            self.WOX5 = result[-1,16]
            self.CLE40 = result[-1,17]    
            self.cellState=[self.CK,self.ARR1, self.SHY2,self.AUXIAAR,self.ARFR, self.ARF10, self.ARF5, self.XAL1, self.PLT, self.AUX,
                            self.SCR, self.SHR, self.MIR165, self.PHB, self.JKD, self.MGP, self.WOX5, self.CLE40]