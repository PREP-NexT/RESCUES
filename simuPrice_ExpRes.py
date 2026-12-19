# %%
# Export restriction: 50% for agriculture sectors in countries
# Other set: extreme rainfall: extreme/moderate/mild wet, dry, and compound
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import FUNC
from process_data import process_data
import time
from datetime import datetime
start_time = time.time()
start_clock = datetime.now()
print("Start time:", start_clock.strftime("%Y-%m-%d %H:%M:%S"))

#%% Load data: Benchmark
IOZ_0, IOV_0, IOX_0, IOF_0, label_T, label_F = process_data()

RR = label_T['Country'].nunique() #189
NN = label_T['Sector'].nunique() #26
RRNN = RR*NN  # 4914
FF = 6 
UU = 1 # Factor

#%% Calculate baseline export
EX_0 = np.zeros((RRNN, 1))
for i in range(RR):
    EX_0[i*NN:(i+1)*NN, 0] = (
        np.sum(IOZ_0[i*NN:(i+1)*NN, :], axis=1) +
        np.sum(IOF_0[i*NN:(i+1)*NN, :], axis=1) -
        np.sum(IOZ_0[i*NN:(i+1)*NN, i*NN:(i+1)*NN], axis=1) -
        IOF_0[i*NN:(i+1)*NN, i]
    )

#%% set scenarios about losses in agriculture sectors

prep_path = '/Users/sophiazhang/Documents/Research/RESCUES/secondary_data/ag_lossExtreme/'
cty_pr = pd.read_csv(prep_path + "country_name.csv")

cty_pr.ISONAME.replace({'YUG':'SRB', "MLI":'MLT','TKM':'UGA',},inplace=True)
label_T.ISO.replace({'SUD':'SDN', "SDS":'SSD'},inplace=True)
cty_io = label_T['ISO'].unique().tolist()

# cty_io_set = set(label_T['ISO'].unique().tolist())
# cty_pr_set = set(cty_pr['ISONAME'])

# cty_only_in_pr = cty_pr_set - cty_io_set
# cty_only_in_io = cty_io_set - cty_pr_set

# cty_only_in_pr = list(cty_only_in_pr)
# cty_only_in_io = list(cty_only_in_io)

models = ['ACCESS-ESM1-5', 'ACCESS-CM2', 'BCC-CSM2-MR', 'CAMS-CSM1-0', 'CanESM5', 
          'CMCC-ESM2', 'MRI-ESM2-0', 'NESM3', 'TaiESM1','CAS-ESM2-0', 'FIO-ESM-2-0', 'MIROC6']  # total 12 
ssp = ["ssp585"]# 126 or 585
extremes = ["pExtreme", "nExtreme", "comExtreme"] 
# "pExtreme", "nExtreme", "comExtreme", "pSevere", "nSevere", "comSevere", "pModerate", "nModerate", "comModerate"
ScenarioSet = [
    f"{extreme}_{model}_{ss}" for extreme in extremes
    for model in models
    for ss in ssp]

# Select the country or countries that impose export restrictions

expResRate = 0.5 # export restriction
expResSec = 2 # Agri
expResCty = ['USA','CHN','IDN','IND'] # Four countries with the largest direct loss in compound extreme scenario
expResYear = [5] # 2 or 5
expResStartYear = 2025

expResScen = []
for country in expResCty:
    for year in expResYear:
        Scen = {'expCty': [country], 'expYear': year}
        expResScen.append(Scen)

extra_scen = [{'expCty': ['USA','CHN','IDN','IND'], 'expYear': 5}]
expResScen.extend(extra_scen)

expResScenName = ['USA_5y','CHN_5y','IDN_5y','IND_5y','CHN-IND-USA-IDN_5y']# 'USA_5y','CHN_5y','IDN_5y','IND_5y','CHN-IND-USA-IDN_5y'

# expResScenName = ['CHN-IND-USA-IDN_5y']
# expCty2 = ["USA","CHN","CAN","NLD","AUS","FRA","TUR","ESP","DEU","VNM"] # Ten countries with the largest agricultural exports
# expCty3 = ["ETH","KGZ","UZB","SLE","LBR","NER","KEN","BDI","NGA","SOM"] # Ten countries with the largest share of agricultural exports to total exports
# expCty4 = ["BLR","ETH","USR","PNG","SGP","LUX","LAO","GHA","MDG","CIV"] # Ten countries with the largest share of agricultural exports to agricultural output


#%%
# ===================== Price mechanism parameters =====================
# Demand side (supplier choice)
chi_prod = 0.4       # demand-side price sensitivity for production agents (χ^P)
chi_final = 0.9      # demand-side price sensitivity for final consumers (χ^F)
gamma_prod = 0.7     # reliability preference for production agents (γ)
gamma_final = 0.4    # reliability preference for final consumers (γ_h)

tau_o = 1.0          # adjustment timescale for order shares (τ_o), in years
tau_s = 1.0          # inventory adjustment timescale (τ_s), in years; default 1
eta_share = 0.3      # max deviation bounds around baseline share (η)

# Price module (cost anchor + market tightness adjustment)
rho_p = 0.3          # speed of price adjustment (ρ)
kappa_p = 1.0        # sensitivity to market tightness (κ)
sigma0 = 1.0         # balanced tightness (σ_0)
mu_markup = 0.1      # markup (μ)

# ============== compute normalized cost-based offer price index p~^t / p~* ==============
def compute_p_cost_index(p_prev, RR, NN, RRNN, E_CZ, E_VA, E_CZ_0, E_VA_0, Z_Dis, IOX_act, IOX_0,
                         mu_markup=0.0, eps=1e-12):
    """
    Returns p_cost_index_t (RRNN,) = \tilde p^t / \tilde p^*
    using previous-period prices p_prev as current input price vector.
    """

    # (1) intermediate unit cost: c_int[k] = sum_{i} a_{i->k}^t * p_i^t
    # Here a aggregated by product i is E_CZ[i,k], and supplier mix for product i is Z_Dis[sup_idx, k]
    c_int = np.zeros((RRNN,), dtype=float)
    for i in range(NN):
        sup_idx = np.arange(i, RRNN, NN)              # all regions producing product i
        w = Z_Dis[sup_idx, :]                         # (RR, RRNN)
        pi = p_prev[sup_idx].reshape(-1, 1)           # (RR, 1)
        weighted_price = np.sum(w * pi, axis=0)       # (RRNN,)
        c_int += E_CZ[i, :] * weighted_price

    # (2) primary input unit cost (factor prices fixed at 1): c_prim = sum_u b_{u,ir}^t
    c_prim = E_VA.reshape(-1)                         # (RRNN,)

    c_total = c_int + c_prim                          # (RRNN,)

    # (3) convex capacity extension penalty phi(l): l = X_act / X*
    l = IOX_act.reshape(-1) / np.maximum(IOX_0.reshape(-1), eps)
    phi = 1.0 + np.maximum(0.0, l - 1.0) ** 2

    # (4) raw offer price and normalize by baseline raw price
    # baseline unit cost at p*=1: c_int* = sum_i E_CZ_0[i,k], c_prim* = E_VA_0[k]
    c_int_star = np.sum(E_CZ_0, axis=0)               # (RRNN,)
    c_prim_star = E_VA_0.reshape(-1)                  # (RRNN,)
    c_star = c_int_star + c_prim_star                 # (RRNN,)

    p_tilde = (1.0 + mu_markup) * c_total * phi
    p_tilde_star = (1.0 + mu_markup) * c_star         # baseline phi=1

    p_cost_index = p_tilde / np.maximum(p_tilde_star, eps)  # baseline=1
    return p_cost_index


#%% Initialization

for e, ers in enumerate(expResScen):

    print(ers)

    for scenario in ScenarioSet:

        print(scenario)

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
        OverProdFa = 1.25
        OverProd = np.ones((UU, RRNN)) #(1, RRNN)
        OverProdSign = np.zeros((UU, RRNN))
        OverProdStep = np.full((UU, RRNN), (OverProdFa -1) / 35)
        OverProdUpBd = np.full((UU, RRNN), OverProdFa)

        # Stock & Order
        StockProdTime = 2 # years of production sustained by stock
        StockMat =  StockProdTime * IOZ_C  #(NN,RRNN)
        StockObj = StockMat + IOZ_C ##(NN,RRNN)

        OrderMat_0 = np.hstack([IOZ_0, IOF_0]) #(RRNN,RRNN+RR) 
        OrderMat = OrderMat_0

        # ===================== Price / reliability state  =====================
        p = np.ones((RRNN,))                      # p^{t-1} state, baseline=1
        R_inter = np.ones((RRNN, RRNN))           # reliability used in attractiveness at time t (from t-1 performance)
        R_final = np.ones((RRNN, RR))             # same for final links

        TT = 35 # Year, start from 2016, end to 2050
        baseYear = 2016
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
                shock = pd.concat([shock, pr_shock[pr_shock["ISONAME"] == country]], ignore_index=True)
            else:
                row = [country] + [0] * (pr_shock.shape[1] - 1)
                shock = pd.concat([shock, pd.DataFrame([row], columns=pr_shock.columns)], ignore_index=True)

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
            IOF_TT[:,:,i] = IOF_0

        # export restriction
        EX = np.zeros((RRNN, RR))
        for country in ers['expCty']:
            ind = cty_io.index(country)
            for i in range(expResSec):
                EX[ind * NN + i, :] = expResRate
                EX[ind * NN + i, ind] = 0

        EX = pd.DataFrame(EX, columns=cty_io, index=label_T['Country_Sector']) 
        EX_year = np.repeat(EX.values[:, :, np.newaxis], ers['expYear'], axis=2)
        EX_TT = np.zeros((RRNN, RR, TT))
        EX_TT[:,:, (expResStartYear - baseYear):(expResStartYear - baseYear + ers['expYear'])] = EX_year


        ######################## Modelling ###################################################  

        E_VA_TT = np.zeros((TT, RRNN))
        IOX_TT = np.zeros((TT, RRNN))
        IOX_TT_max = np.zeros((TT, RRNN))
        IOV_Sum_TT = np.zeros((TT, RRNN))
        IOF_t = np.zeros((RRNN, RR, TT))
        OrderMat_TT = np.zeros((RRNN, RRNN+RR, TT))

        E_VA_TT[0, :] = E_VA_0
        IOX_TT[0, :] = IOX_0
        IOX_TT_max[0, :] = IOX_0
        IOV_Sum_TT[0, :] = IOV_0
        IOF_t[:,:,0] = IOF_0
        OrderMat_TT[:,:,0] = OrderMat_0

        StockUse_TT = np.zeros((TT, RRNN))
        StockAdd_TT = np.zeros((TT, RRNN))
        StockMat_TT = np.zeros((TT, RRNN))

        DirectDamage = np.zeros((TT, RRNN))
        results_save =  np.empty((TT+1, 12), dtype=object)
        results_save[0,:] = ["IOV_t","IOX_t_max","IOX_t","x_dis_inter","x_dis_final", "StockUse","StockAdd",
                            "StockMat","StockGap","OrderMat_final","OrderMat_inter","OrderMat"]

        for t in range(1, TT):

            print(t)

            # ===================== (0) freeze last-period order matrix for current distribution =====================
            OrderMat_prev = OrderMat.copy()      # this is orders placed at t-1, used for distribution at t

            # ===================== (1) Production under constraints (unchanged) =====================
            Shock_Cons = np.zeros((UU, RRNN))  # Primary input coefficient
            Shock_Cons[0, :] = shock_TT[:, :, t].reshape(1, -1, order='F') #(1,RRNN) only production input constraint
            IOV_t = IOV_0 * (1 + Shock_Cons) * OverProd # (1,RRNN)
    
            IOX_t_max = FUNC.Production_max(StockMat, E_CZ, IOV_t, E_VA, IOX_0, NN, mat_key, OverProd)  # maximum production capacity
            IOX_t_max = np.array(IOX_t_max).reshape(1, -1) # (1,RRNN) 
    
            IOX_t = FUNC.Production(StockMat, E_CZ, IOV_t, E_VA, OrderMat, IOX_0, NN, mat_key, OverProd)  #consider orders from its clients
            IOX_t = np.array(IOX_t).reshape(1, -1) ##(1,RRNN)
            
            IOX_t_max[0,:] = np.minimum(IOX_t_max, IOX_t_max * (1 + Shock_Cons))

            IOX_t[0,:] = np.minimum(IOX_t, IOX_t * (1 + Shock_Cons))

            # ===================== (2) Price for current period t: cost-based offer price index p^t =====================
            # p is the state p^{t-1}. We compute p_t (proxy for p^t) for rationing weights in this period.
            p_prev = p.copy()  # this is p^{t-1}
            p_t = compute_p_cost_index(
                p_prev=p_prev, RR=RR, NN=NN, RRNN=RRNN,
                E_CZ=E_CZ, E_VA=E_VA, E_CZ_0=E_CZ_0, E_VA_0=E_VA_0,
                Z_Dis=Z_Dis, IOX_act=IOX_t.reshape(-1), IOX_0=IOX_0.reshape(-1),
                mu_markup=mu_markup
            )
            p_t = np.clip(p_t, 0.1, 10.0)

            
            # ===================== (3) Distribution at time t using OrderMat_prev =====================
            IOX_vec = IOX_t.reshape(-1)  # (RRNN,)
            EX0_vec = EX_0.reshape(-1)   # (RRNN,)

            # ===================== STEP 1: Baseline distribution =====================
            x_dis_inter = np.zeros((RRNN, RRNN))
            x_dis_final = np.zeros((RRNN, RR))

            for ir in range(RRNN):
                supply = float(IOX_t[0, ir])

                # ---- intermediate first ----
                dem_inter = OrderMat_prev[ir, :RRNN].copy()
                tot_inter = float(np.sum(dem_inter))

                if tot_inter <= 1e-12:
                    delivered_inter = 0.0 * dem_inter
                elif supply >= tot_inter:
                    delivered_inter = dem_inter
                else:
                    # proportional rationing by claims (orders placed at t-1)
                    delivered_inter = (dem_inter / tot_inter) * supply

                x_dis_inter[ir, :] = delivered_inter

                rem = supply - float(np.sum(delivered_inter))
                if rem < 0:
                    rem = 0.0

                # ---- remaining to final ----
                dem_final = OrderMat_prev[ir, RRNN:(RRNN + RR)].copy()
                tot_final = float(np.sum(dem_final))

                if tot_final <= 1e-12 or rem <= 1e-12:
                    delivered_final = 0.0 * dem_final
                else:
                    delivered_final = (dem_final / tot_final) * rem

                x_dis_final[ir, :] = delivered_final
                
            # ===================== STEP 2: Apply export restriction (exports only) =====================
            x_inter = x_dis_inter.copy()
            x_final = x_dis_final.copy()

            # split into export vs local blocks (by producer home region)
            x_inter_ex  = np.zeros_like(x_inter)
            x_final_ex  = np.zeros_like(x_final)
            x_inter_loc = np.zeros_like(x_inter)
            x_final_loc = np.zeros_like(x_final)

            for r in range(RR):
                sl = slice(r * NN, (r + 1) * NN)

                # export portions: keep all, then zero out domestic destination(s)
                x_inter_ex[sl, :] = x_inter[sl, :]
                x_inter_ex[sl, sl] = 0.0              # domestic intermediate block removed from exports

                x_final_ex[sl, :] = x_final[sl, :]
                x_final_ex[sl, r] = 0.0               # domestic final destination removed from exports

                # domestic portions are residuals
                x_inter_loc[sl, :] = x_inter[sl, :] - x_inter_ex[sl, :]
                x_final_loc[sl, :] = x_final[sl, :] - x_final_ex[sl, :]

            # export quota factor (1 - δ); foreign destinations δ=0.5, domestic δ=0
            # cap_ir = min_h (1 - δ_{ir->h}^t) * EX_ir^*
            EX_cap = 1.0 - EX_TT[:, :, t]                 # (RRNN, RR)
            EX_cap_min = np.min(EX_cap, axis=1)           # (RRNN,)

            x_inter_ex_adj = np.zeros_like(x_inter_ex)
            x_final_ex_adj = np.zeros_like(x_final_ex)

            for ir in range(RRNN):
                cap = float(EX_cap_min[ir] * EX0_vec[ir])  # scalar quota

                inter_ex_sum = float(np.sum(x_inter_ex[ir, :]))
                final_ex_sum = float(np.sum(x_final_ex[ir, :]))

                # intermediate-first quota enforcement
                if inter_ex_sum >= cap and inter_ex_sum > 0:
                    x_inter_ex_adj[ir, :] = x_inter_ex[ir, :] / inter_ex_sum * cap
                    x_final_ex_adj[ir, :] = 0.0

                elif inter_ex_sum + final_ex_sum >= cap:
                    x_inter_ex_adj[ir, :] = x_inter_ex[ir, :]
                    rem = cap - inter_ex_sum
                    if rem < 0:
                        rem = 0.0
                    if final_ex_sum > 0:
                        x_final_ex_adj[ir, :] = x_final_ex[ir, :] / final_ex_sum * rem
                    else:
                        x_final_ex_adj[ir, :] = 0.0

                else:
                    # not binding
                    x_inter_ex_adj[ir, :] = x_inter_ex[ir, :]
                    x_final_ex_adj[ir, :] = x_final_ex[ir, :]


            # ===================== STEP 3: Reallocate curtailed exports to domestic users =====================
            x_inter_loc_adj = np.zeros_like(x_inter_loc)
            x_final_loc_adj = np.zeros_like(x_final_loc)

            for ir in range(RRNN):
                exported_adj = float(np.sum(x_inter_ex_adj[ir, :]) + np.sum(x_final_ex_adj[ir, :]))
                local_supply = float(IOX_vec[ir] - exported_adj)
                if local_supply < 0:
                    local_supply = 0.0

                inter_loc_sum = float(np.sum(x_inter_loc[ir, :]))
                final_loc_sum = float(np.sum(x_final_loc[ir, :]))
                total_loc = inter_loc_sum + final_loc_sum

                if total_loc > 1e-12:
                    x_inter_loc_adj[ir, :] = x_inter_loc[ir, :] / total_loc * local_supply
                    x_final_loc_adj[ir, :] = x_final_loc[ir, :] / total_loc * local_supply
                else:
                    # no domestic claims => nothing to reallocate
                    x_inter_loc_adj[ir, :] = 0.0
                    x_final_loc_adj[ir, :] = 0.0

            x_dis_inter = x_inter_ex_adj + x_inter_loc_adj
            x_dis_final = x_final_ex_adj + x_final_loc_adj

            x_dis_inter[np.isnan(x_dis_inter)] = 0
            x_dis_final[np.isnan(x_dis_final)] = 0


            # ===================== (4) Reliability update: R^t is based on (t-1) performance, so we compute R_next now =====================
            # Here, the deliveries we just computed are "t" deliveries of orders from t-1.
            # They will form reliability used at time (t+1), i.e., R^{t+1}.
            denom_inter = np.maximum(OrderMat_prev[:, :RRNN], 1e-12)
            R_inter_next = np.clip(x_dis_inter / denom_inter, 0.0, 1.0)

            denom_final = np.maximum(OrderMat_prev[:, RRNN:(RRNN + RR)], 1e-12)
            R_final_next = np.clip(x_dis_final / denom_final, 0.0, 1.0)

            # ===================== (5) Inventory update (unchanged logic, but uses realized deliveries x_dis_inter) =====================
            StockUse = np.multiply(np.tile(IOX_t, (NN, 1)), E_CZ)
            StockAdd = np.matmul(I_Sum, x_dis_inter)
            StockMat = StockMat - StockUse + StockAdd

            StockGap = StockObj - StockMat
            StockGap[StockGap < 0] = 0
            StockMat[StockMat < 0] = 0

            # ===================== (6) Technology adjustments =====================
            SectOrd = np.matmul(I_Sum,  OrderMat_prev[:, :RRNN]) # use t-1 orders (placed last period)
            SectDis = np.matmul(I_Sum, x_dis_inter) # (NN, RRNN) distrubution of an intermediate product i

            # Production technology adjustment 1 (intermediate input coeff)
            E_CZ = np.matmul(SectOrd, np.diag(1 / np.sum(OrderMat, axis=1)))
            diff_Sect = SectOrd - SectDis
            diff_Coef = E_CZ_0 - E_CZ
            mask = SectOrd > SectDis # boolean array where 'True' indicates 'Case of scarcity', 'False' indicates 'Case of NO scarcity'

            TechProFa = 0.1  # Maximum rate of technical progress, 10% improvement
            TechAdapTime = 5 # timescale for this technology adaptation is set as xx years

            E_CZ = np.where(mask, 
                            E_CZ - (diff_Sect / SectOrd) * E_CZ / TechAdapTime, 
                            E_CZ + (diff_Coef / E_CZ) * diff_Coef / TechAdapTime) 
            
            E_CZ = np.maximum(E_CZ, (1 - TechProFa) * E_CZ_0) 
            E_CZ = np.minimum(E_CZ, E_CZ_0) # maximum is E_CZ_0, i.e., no technical progress
        
            # Production technology adjustment 2 (primary input coeff)
            E_VA = np.matmul(IOV_t, np.diag(1 / IOX_t[0,:]))
            mask = IOV_0 > IOV_t # boolean array where 'True' indicates 'Case of scarcity', 'False' indicates 'Case of NO scarcity'

            E_VA = np.where(mask, 
                            E_VA - (IOV_0 - IOV_t) / IOV_0 * E_VA / TechAdapTime, 
                            E_VA + (E_VA_0 - E_VA) / E_VA_0 * (E_VA_0 - E_VA) / TechAdapTime) 
            
            E_VA = np.maximum(E_VA, (1 - TechProFa) * E_VA_0)
            E_VA = np.minimum(E_VA, E_VA_0) # maximum is E_VA_0, i.e., no technical progress

            # ===================== (7) Demand module: update shares via attractiveness-logit-inertia =====================
            # Total intermediate orders for each (i, buyer k) driven by StockGap (keeps your main logic)
            # Then allocate across regions r using updated Z_Dis as θ shares.
            dt = 1.0  # one year
            adj = dt / max(tau_o, 1e-12)

            # buyers observe last-period price p^(t-1) when placing orders at time t
            log_p = np.log(np.maximum(p_prev, 1e-12))

            # ---------- 7.1 update intermediate shares θ (Z_Dis) ----------
            Z_new = Z_Dis.copy()
            for i in range(NN):
                sup_idx = np.arange(i, RRNN, NN)      # RR suppliers for product i

                theta_prev = np.maximum(Z_Dis[sup_idx, :], 1e-12)      # θ^(t-1)
                ln_theta = np.log(theta_prev)

                rel = np.maximum(R_inter[sup_idx, :], 1e-12)           # R^t (from t-1 performance)
                ln_rel = np.log(rel)

                lp = log_p[sup_idx].reshape(-1, 1)                     # ln p^(t-1)

                A = ln_theta - chi_prod * lp + gamma_prod * ln_rel   # attractiveness

                A_max = np.max(A, axis=0, keepdims=True)
                expA = np.exp(A - A_max)
                s = expA / np.maximum(np.sum(expA, axis=0, keepdims=True), 1e-12)

                theta_upd = theta_prev + adj * (s - theta_prev)

                theta_star = np.maximum(Z_Dis_0[sup_idx, :], 1e-12)
                lb = (1 - eta_share) * theta_star
                ub = (1 + eta_share) * theta_star
                theta_upd = np.minimum(np.maximum(theta_upd, lb), ub)

                Z_new[sup_idx, :] = theta_upd

            Z_Dis = Z_new

            # ---------- 7.2 total intermediate demand for each product i and buyer js (Eq. S16) ----------
            # Inventory replenishment term: (S_target - S^t) * dt / tau_s
            InvAdj = StockGap * (dt / max(tau_s, 1e-12))     # (NN, RRNN)

            # Production requirement term: sum_r a_{ir->js}^t * X_hat_js^(t+1)
            # Here we set X_hat^(t+1) = X_act^t, and a aggregated by i is E_CZ[i,js]
            X_hat = np.tile(IOX_t, (NN, 1))                   # (NN, RRNN)
            ProdNeed = E_CZ * X_hat                           # (NN, RRNN)

            TotProdOrd_i_js = InvAdj + ProdNeed               # (NN, RRNN)

            # Allocate to suppliers using θ: ProdOrdDem_(ir<-js)^t = TotProdOrd_(i<-js)^t * θ_(ir<-js)^t
            OrderMat[:, :RRNN] = np.multiply(np.tile(TotProdOrd_i_js, (RR, 1)), Z_Dis)

            # keep your cap that orders cannot exceed baseline IOZ_0
            a = OrderMat[:, :RRNN]
            b = IOZ_0
            a[b < a] = b[b < a]
            OrderMat[:, :RRNN] = a

            # ---------- 7.3 update final shares θ_h (F_Dis) ----------
            TotFinlOrd = np.matmul(I_Sum, IOF_TT[:, :, t - 1])   # (NN, RR), your exogenous rule kept
            F_new = F_Dis.copy()

            for i in range(NN):
                sup_idx = np.arange(i, RRNN, NN)

                theta_prev = np.maximum(F_Dis[sup_idx, :], 1e-12)
                ln_theta = np.log(theta_prev)

                rel = np.maximum(R_final[sup_idx, :], 1e-12)
                ln_rel = np.log(rel)

                lp = log_p[sup_idx].reshape(-1, 1)

                A = ln_theta - chi_final * lp + gamma_final * ln_rel

                A_max = np.max(A, axis=0, keepdims=True)
                expA = np.exp(A - A_max)
                s = expA / np.maximum(np.sum(expA, axis=0, keepdims=True), 1e-12)

                theta_upd = theta_prev + adj * (s - theta_prev)

                theta_star = np.maximum(F_Dis_0[sup_idx, :], 1e-12)
                lb = (1 - eta_share) * theta_star
                ub = (1 + eta_share) * theta_star
                theta_upd = np.minimum(np.maximum(theta_upd, lb), ub)

                F_new[sup_idx, :] = theta_upd

            F_Dis = F_new

            # allocate total final demand across suppliers using θ_h
            OrderMat[:, RRNN:(RRNN + RR)] = np.multiply(np.tile(TotFinlOrd, (RR, 1)), F_Dis)

            # cap final orders by baseline IOF_0
            a = OrderMat[:, RRNN:(RRNN + RR)]
            b = IOF_0
            a[b < a] = b[b < a]
            OrderMat[:, RRNN:(RRNN + RR)] = a

            # ===================== (8) Overproduction module (unchanged) =====================
            OverProdSign = FUNC.OverProdSignFun(StockMat, E_CZ, IOV_t, E_VA, OrderMat, IOX_0, UU, RR, NN)
            OverProd = OverProd + OverProdSign * OverProdStep
            OverProd[OverProd < 1] = 1
            OverProd[OverProd > OverProdUpBd] = OverProdUpBd[OverProd > OverProdUpBd]

            # ===================== (9) Price dynamics: update to p^(t+1) (Eq. in Price module) =====================
            # market tightness sigma^t uses total incoming demand at time t and actual output at time t
            TotOrdDem_t = np.sum(OrderMat, axis=1)                 # TotOrdDem^t
            sigma_t = TotOrdDem_t / np.maximum(IOX_t.reshape(-1), 1e-12)

            # target: p~^t * (sigma^t/sigma0)^kappa
            p_target = p_t * (sigma_t / sigma0) ** kappa_p

            # update: p^(t+1) = p^t + rho*(target - p^t), where current state p^t is p_prev
            p = p_prev + rho_p * (p_target - p_prev)
            p = np.clip(p, 0.1, 10.0)

            # ===================== (10) advance reliability state to next period =====================
            R_inter = R_inter_next
            R_final = R_final_next

            # =====================  =====================

            IOX_TT[t, :] = IOX_t

            E_VA_TT[t, :] = E_VA.reshape(-1)

            IOX_TT_max[t, :] = IOX_t_max

            IOV_Sum_TT[t, :] = IOX_t - np.sum(StockUse, axis=0)

            OrderMat_TT[:, :, t] = OrderMat

            StockUse_TT[t, :] = np.sum(StockUse, axis=0)
            StockAdd_TT[t, :] = np.sum(StockAdd, axis=0)
            StockMat_TT[t, :] = np.sum(StockMat, axis=0)
    
            # Name1 = "/Users/sophiazhang/Documents/Research/RESCUES/Results/TechProExpResExtreme_new/temp/" + expResScenName[e] + "_" + scenario +"_order_" +str(t) + ".csv"
            # np.savetxt(Name1, OrderMat, delimiter=",")

            # print(np.sum(IOX_t) / np.sum(IOX_0))

            # results_save[t,:] = [
            # np.sum(IOV_t, axis=1),
            # np.sum(IOX_t_max, axis=1),
            # np.sum(IOX_t, axis=1), 
            # np.sum(x_dis_inter), 
            # np.sum(x_dis_final),
            # np.sum(StockUse),
            # np.sum(StockAdd),
            # np.sum(StockMat),
            # np.sum(StockGap),
            # np.sum(OrderMat[:,RRNN:(RRNN + RR)]),
            # np.sum(OrderMat[:, 0:(RRNN)]), 
            # np.sum(OrderMat)] 
            
            # DirectDamage[t,:] = IOV_0 * shock_TT[:,:,t].reshape(1, -1, order='F')
        
        # sum for all sector
        Name2 = "/Users/sophiazhang/Documents/Research/RESCUES/Results_with_price/TechProExpResExtreme/" + expResScenName[e] + "_" + scenario + "_IOX.csv"
        np.savetxt(Name2, IOX_TT, delimiter=",")

        Name3 = "/Users/sophiazhang/Documents/Research/RESCUES/Results_with_price/TechProExpResExtreme/" + expResScenName[e] + "_" + scenario + "_E_VA.csv"
        np.savetxt(Name3, E_VA_TT, delimiter=",")


        # sum for agri sector
        # csum = np.zeros((RR, RR + RR, TT))
        # bs_csum = np.load("/Users/sophiazhang/Documents/Research/RESCUES/Results/TechProExpResExtreme/temp/ag/order_0_cty.npy")
        # csum[:,:,0] = bs_csum 

        # for y in range(1, TT):
    
        #     data = OrderMat_TT[:,:,y]
        #     inter = data[:, 0:RRNN]
        #     final = data[:, (RRNN):(RRNN+RR)]

        #     inter_csum_col = np.zeros((RRNN, RR)) # sum along column
        #     for j in range(RR):
        #         inter_csum_col[:, j] = inter[:, j * NN:(j + 1) * NN].sum(axis=1) # (RRNN, RR) sum over all sectors

        #     inter_csum = np.zeros((RR, RR))  # sum along row
        #     final_csum = np.zeros((RR, RR))
        #     for i in range(0,189): 
        #         temp1 = inter_csum_col[i * NN:(i + 1) * NN,:]
        #         inter_csum[i, :] = temp1[0:2, :].sum(axis=0) # (RR,RR)
        #         temp2 = final[i * NN:(i + 1) * NN,:]
        #         final_csum[i, :] = temp2[0:2, :].sum(axis=0) # (RR,RR)

        #     csum[:, :, y] = np.hstack([inter_csum, final_csum])
        
        # Name4 = "/Users/sophiazhang/Documents/Research/RESCUES/Results_with_price/TechProExpResExtreme/temp/ag/" + expResScenName[e] + "_" + scenario +"_order"
        # np.save(Name4, csum)

        # sum for all sectors
        # csum = np.zeros((RR, RR + RR, TT))
        # bs_csum = np.load("/Users/sophiazhang/Documents/Research/RESCUES/Results/TechProExpResExtreme/temp/order_0_cty.npy")
        # csum[:,:,0] = bs_csum 

        # for y in range(1, TT):
    
        #     data = OrderMat_TT[:,:,y]
        #     inter = data[:, 0:RRNN]
        #     final = data[:, (RRNN):(RRNN+RR)]

        #     inter_csum_col = np.zeros((RRNN, RR)) # sum along column
        #     for j in range(RR):
        #         inter_csum_col[:, j] = inter[:, j * NN:(j + 1) * NN].sum(axis=1)

        #     inter_csum = np.zeros((RR, RR))  # sum along row
        #     final_csum = np.zeros((RR, RR))
        #     for i in range(RR): 
        #         temp1 = inter_csum_col[i * NN:(i + 1) * NN,:]
        #         inter_csum[i, :] = temp1.sum(axis=0) # (RR,RR)
        #         temp2 = final[i * NN:(i + 1) * NN,:]
        #         final_csum[i, :] = temp2.sum(axis=0) # (RR,RR)

        #     csum[:, :, y] = np.hstack([inter_csum, final_csum])
        
        # Name5 = "/Users/sophiazhang/Documents/Research/RESCUES/Results_with_price/TechProExpResExtreme/temp/" + expResScenName[e] + "_" + scenario +"_order"
        # np.save(Name5, csum)

print("done")
end_time = time.time()
end_clock = datetime.now()
elapsed = end_time - start_time
hours = int(elapsed // 3600)
minutes = int((elapsed % 3600) // 60)
seconds = elapsed % 60
print("End time:", end_clock.strftime("%Y-%m-%d %H:%M:%S"))
print(f"Total running time: {hours} h {minutes} min {seconds:.2f} s") 
# %%
