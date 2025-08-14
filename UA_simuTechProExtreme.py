# %%
import numpy as np
import pandas as pd
import FUNC

from process_data import process_data

#%% Load data: Benchmark
label_T = pd.read_csv("./Eora26_2016_bp/labels_T.csv",index_col=0)
label_T['Country_Sector'] = label_T.apply(lambda row: f"{row['Country']}_{row['Sector']}", axis=1)
label_T.ISO.replace({'SUD':'SDN', "SDS":'SSD'},inplace=True)
label_T = label_T.iloc[:4914,:]

IOZ_0, IOV_0, IOX_0, IOF_0 = process_data()

RR = label_T['Country'].nunique() #189
NN = label_T['Sector'].nunique() #26
RRNN = RR*NN  # 4914
FF = 6 
UU = 1 # Factor

#%% set scenarios about losses in agriculture sectors
prep_path = './secondary_data/ag_lossExtreme/'
cty_pr = pd.read_csv(prep_path + "country_name.csv")

cty_pr.ISONAME.replace({'YUG':'SRB', "MLI":'MLT','TKM':'UGA',},inplace=True)
label_T.ISO.replace({'SUD':'SDN', "SDS":'SSD'},inplace=True)
cty_io = label_T['ISO'].unique().tolist()

un_factor_set = pd.read_csv("./secondary_data/exp_design_LHS.csv", index_col=0)

extremes = ["pExtreme", "nExtreme", "comExtreme", "pSevere", "nSevere", "comSevere", "pModerate", "nModerate", "comModerate"]
ScenarioSet= [f"{extreme}_ssp585" for extreme in extremes] 
print(ScenarioSet)

#%% Initialization

for scenario in ScenarioSet:

    print(scenario)

    for simu in range(un_factor_set.shape[0]):

        print(simu)

        un_fa = un_factor_set.iloc[simu,:]

        #  preprocess data
        I_NN = np.eye(NN)
        I_Sum = np.tile(I_NN, (1, RR)) #Replicate diagonal matrix (NN，RRNN)
   
        IOZ_C = I_Sum.dot(IOZ_0) #(NN,RRNN) sum of intermediate use by sector
        Z_Dis_0 = IOZ_0 / np.tile(IOZ_C, (RR, 1)) #(RRNN,RRNN)，intermediate distribution coefficients, regional contribution of unique products
        Z_Dis_0[np.isnan(Z_Dis_0)] = 0  
        Z_Dis =  Z_Dis_0

        IOF_C = I_Sum.dot(IOF_0) # (NN, RR) sum of final use by sector 
        F_Dis_0 = IOF_0 / np.tile(IOF_C, (RR, 1))  #(RRNN, RR) final demand distribution coefficients
        F_Dis_0[np.isnan(F_Dis_0)] = 0
        F_Dis =  F_Dis_0

        E_CZ_0 = np.matmul(IOZ_C, np.diag(1 / IOX_0[0,0:RRNN])) # (NN,RRNN) intermediate input coefficients to produce one unit of x
        E_VA_0 = np.matmul(IOV_0, np.diag(1 / IOX_0[0,0:RRNN]))  #(1,RRNN) value-added input coefficients to produce one unit of x
        E_CZ_0[np.isnan(E_CZ_0)] = 0
        E_VA_0[np.isnan(E_VA_0)] = 0 
        E_CZ = E_CZ_0
        E_VA = E_VA_0

        no_input = np.repeat(NN, RRNN)
        mat_key = IOZ_C < 0.00001 * np.tile(IOX_0, (NN, 1)) # (NN,RRNN) # logical value, FALSE if the condition is not met

        # Overproduction module
        OverProdFa = un_fa[2]
        OverProd = np.ones((UU, RRNN)) #(1, RRNN)
        OverProdSign = np.zeros((UU, RRNN))
        OverProdStep = np.full((UU, RRNN), (OverProdFa - 1) / 35)
        OverProdUpBd = np.full((UU, RRNN), OverProdFa)

        # Stock & Order

        StockProdTime = un_fa[5] # years of production sustained by stock
        StockMat = StockProdTime * IOZ_C  #(NN,RRNN)
        StockObj = StockMat + IOZ_C ##(NN,RRNN)

        OrderMat_0 = np.hstack([IOZ_0, IOF_0]) #(RRNN,RRNN+RR) 
        OrderMat = OrderMat_0

        # # Initialization

        TT = 35# Year
    
        Sect = list(range(2)) # Agri

        shock_TT = np.zeros((NN, RR, TT)) #(NN,RR,TT)

        filename = prep_path + "w_losses_" + scenario + "_ag.csv"
        pr_shock = pd.read_csv(filename) 
        pr_shock.ISONAME.replace({'YUG':'SRB', "MLI":'MLT','TKM':'UGA',},inplace=True)
        shock = pd.DataFrame(columns=pr_shock.columns)
        for country in cty_io:
        # Check if the country exists in pr_shock
            if country in pr_shock["ISONAME"].values:
            # Append the row with the country name and values from pr_shock
                shock = shock.append(pr_shock[pr_shock["ISONAME"] == country])
            else:
                row = [country] + [0] * (pr_shock.shape[1] - 1)
                shock = shock.append(pd.Series(row, index=pr_shock.columns), ignore_index=True)

        # intermediate input constraints    
        for t in range(TT):
            for i in range(len(cty_io)):
                country = cty_io[i]
                if country in shock["ISONAME"].values:
                    country_shock = shock.loc[shock["ISONAME"] == country].iloc[0, t+3] # begin with year 2016
                    shock_TT[Sect, i, t] = country_shock / 100  # (NN,RR,TT) negative value

        #shock_TT = np.zeros((NN, RR, TT)) 

        # final demand constraints
        IOF_TT = np.zeros((RRNN, RR, TT)) # (RRNN,RR,TT)
        for i in range(TT):
            IOF_TT[:,:,i] = 1 * (i+1) * IOF_0

        ######################## Modelling ###################################################  

        IOX_TT = np.zeros((TT, RRNN))
        IOX_TT_max = np.zeros((TT, RRNN))
        IOV_Sum_TT = np.zeros((TT, RRNN))
        IOF_t = np.zeros((RRNN, RR, TT))

        IOX_TT[0, :] = IOX_0
        IOX_TT_max[0, :] = IOX_0
        IOV_Sum_TT[0, :] = IOV_0
        IOF_t[:,:,0] = IOF_0

        StockUse_TT = np.zeros((TT, RRNN))
        StockAdd_TT = np.zeros((TT, RRNN))
        StockMat_TT = np.zeros((TT, RRNN))
        OrderMat_TT = np.zeros((TT, RRNN + RR))

        DirectDamage = np.zeros((TT, RRNN))

        for t in range(1, TT):

            print(t)

            # Production under constraints
        
            Shock_Cons = np.zeros((UU, RRNN))  # Primary input coefficient
            Shock_Cons[0, :] = shock_TT[:, :, t].reshape(1, -1, order='F') #(1,RRNN) only production input constraint
            IOV_t = IOV_0 * (1 + Shock_Cons) * OverProd # (1,RRNN)
  
            IOX_t_max = FUNC.Production_max(StockMat, E_CZ, IOV_t, E_VA, IOX_0, NN, mat_key, OverProd)  # maximum production capacity
            IOX_t_max = np.array(IOX_t_max).reshape(1, -1) # (1,RRNN) 
  
            IOX_t = FUNC.Production(StockMat, E_CZ, IOV_t, E_VA, OrderMat, IOX_0, NN, mat_key, OverProd)  #consider orders from its clients
            IOX_t = np.array(IOX_t).reshape(1, -1) ##(1,RRNN)
        
            IOX_t_max[0,:] = np.minimum(IOX_t_max, IOX_t_max * (1 + Shock_Cons))

            IOX_t[0,:] = np.minimum(IOX_t, IOX_t * (1 + Shock_Cons))

            # AlLocation to intermediate demand
                              
            row_sums = np.sum(OrderMat, axis=1)  
        
            IOX_t_Dis_max = (OrderMat.T / row_sums).T * np.tile(IOX_t_max, (RRNN + RR, 1)).T
        
            IOX_t_Dis = (OrderMat.T / row_sums).T * np.tile(IOX_t, (RRNN + RR, 1)).T

            x_dis_inter = IOX_t_Dis[:, :RRNN]
        
            x_dis_final = IOX_t_Dis[:, RRNN:(RRNN + RR)]  
  
            # Recover of inventory and capital stock
        
            StockUse = np.multiply(np.tile(IOX_t, (NN, 1)), E_CZ) #(NN,RRNN) element-wise multiplication
  
            StockAdd = np.matmul(I_Sum, x_dis_inter) # (NN,RRNN)=(NN,RRNN)*(RRNN,RRNN)  matrix multiplication 
  
            StockMat = StockMat - StockUse + StockAdd #(NN,RRNN)

            # Stock & Order
  
            StockGap = StockObj - StockMat #(NN,RRNN)
  
            StockGap[StockGap < 0] = 0

            StockMat[StockMat < 0] = 0

            # Production technology adjustment 1 (intermediate input coeff)

            SectOrd = np.matmul(I_Sum, OrderMat[:, :RRNN]) # (NN, RRNN) order for an intermediate product i

            SectDis = np.matmul(I_Sum, x_dis_inter) # (NN, RRNN) distrubution of an intermediate product i

            E_CZ = np.matmul(SectOrd, np.diag(1 / np.sum(OrderMat, axis=1)))

            diff_Sect = SectOrd - SectDis

            diff_Coef = E_CZ_0 - E_CZ

            mask = SectOrd > SectDis # boolean array where 'True' indicates 'Case of scarcity', 'False' indicates 'Case of NO scarcity'

            TechProFa = un_fa[0]  # Maximum rate of technical progress, TechProFactor improvement
            TechAdapTime = un_fa[3] # timescale for this technology adaptation 

            E_CZ = np.where(mask, E_CZ - (diff_Sect / SectOrd) * E_CZ / TechAdapTime, E_CZ + (diff_Coef / E_CZ) * diff_Coef / TechAdapTime) 
        
            E_CZ = np.maximum(E_CZ, (1 - TechProFa) * E_CZ_0) 
            E_CZ = np.minimum(E_CZ, E_CZ_0) # maximum is E_CZ_0, i.e., no technical regression
        
            # Production technology adjustment 2 (primary input coeff)

            E_VA = np.matmul(IOV_t, np.diag(1 / IOX_t[0,:]))

            mask = IOV_0 > IOV_t # boolean array where 'True' indicates 'Case of scarcity', 'False' indicates 'Case of NO scarcity'

            E_VA = np.where(mask, E_VA - (IOV_0 - IOV_t) / IOV_0 * E_VA / TechAdapTime, E_VA + (E_VA_0 - E_VA) / E_VA_0 * (E_VA_0 - E_VA) / TechAdapTime) 
        
            E_VA = np.maximum(E_VA, (1 - TechProFa) * E_VA_0)
            E_VA = np.minimum(E_VA, E_VA_0) # minimum is E_VA_0, i.e., no technical progress

            # Demand - Orders placed with suppliers based on inventory shortfalls from the previous period

            DemAdjFa = un_fa[1] # demand adjustment rate
            DemAdapTime = un_fa[4] # timescale for this demand adaptation 

            Z_Dis = Z_Dis + (x_dis_inter / np.tile(np.matmul(I_Sum, x_dis_inter), (RR, 1)) - OrderMat[:, :RRNN] / np.tile(np.matmul(I_Sum, OrderMat[:, :RRNN]), (RR, 1))) / DemAdapTime #(RRNN,RRNN)

            Z_Dis = np.maximum(Z_Dis, (1 - DemAdjFa) * Z_Dis_0) # Minimum rate of demand adjustment: (1 - DemAdjRate) * Z_Dis_0
            Z_Dis = np.minimum(Z_Dis, (1 + DemAdjFa) * Z_Dis_0) # Maximum rate of demand adjustment: (1 + DemAdjRate) * Z_Dis_0

            OrderMat[:, :RRNN] = np.multiply(np.tile(StockGap, (RR, 1)), Z_Dis)

            a = OrderMat[:, 0:(RRNN)]
        
            b = IOZ_0
        
            a[b<a] = b[b<a]
        
            OrderMat[:, 0:(RRNN)] = a

            TotFinlOrd = np.matmul(I_Sum, IOF_TT[:, :, t-1]) # (NN, RR)

            F_Dis = F_Dis + (x_dis_final / np.tile(np.matmul(I_Sum, x_dis_final), (RR, 1)) - OrderMat[:, RRNN:(RRNN + RR)] / np.tile(np.matmul(I_Sum, OrderMat[:, RRNN:(RRNN + RR)]), (RR, 1))) / DemAdapTime #(RRNN,RR)

            F_Dis = np.maximum(F_Dis, (1 - DemAdjFa) * F_Dis_0) # Minimum rate of demand adjustment: (1 - DemAdjRate) * F_Dis_0
            F_Dis = np.minimum(F_Dis, (1 + DemAdjFa) * F_Dis_0) # Maximum rate of demand adjustment: (1 + DemAdjRate) * F_Dis_0

            OrderMat[:, RRNN:(RRNN + RR)] = np.multiply(np.tile(TotFinlOrd, (RR, 1)), F_Dis)

            a = OrderMat[:,(RRNN):(RRNN+RR)]

            b = IOF_0 #(RRNN,RR)

            a[b < a] = b[b < a]

            OrderMat[:,RRNN:(RRNN + RR)] = a

            # Overproduction module

            OverProdSign = FUNC.OverProdSignFun(StockMat, E_CZ, IOV_t, E_VA, OrderMat, IOX_0, UU, RR, NN)

            OverProd = OverProd + OverProdSign * OverProdStep
        
            OverProd[np.where(OverProd < 1)] = 1
        
            OverProd[np.where(OverProd > OverProdUpBd)] = OverProdUpBd[np.where(OverProd > OverProdUpBd)]


            IOX_TT[t, :] = IOX_t

            IOX_TT_max[t, :] = IOX_t_max

            IOV_Sum_TT[t, :] = IOX_t - np.sum(StockUse, axis=0)

            StockUse_TT[t, :] = np.sum(StockUse, axis=0)
            StockAdd_TT[t, :] = np.sum(StockAdd, axis=0)
            StockMat_TT[t, :] = np.sum(StockMat, axis=0)
            OrderMat_TT[t, :] = np.sum(OrderMat, axis=0)

            print(np.sum(IOX_t) / np.sum(IOX_0))
        
        rPath = "./Results/UA_TechPro/"
        Name = rPath + "IOXExtreme/" + scenario + "_" + str(simu) + ".csv"
        np.savetxt(Name, IOX_TT, delimiter=",")


# %%
