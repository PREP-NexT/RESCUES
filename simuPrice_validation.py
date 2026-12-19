# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import FUNC
import time
from datetime import datetime
from pathlib import Path

from process_data import process_data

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

# set scenarios about losses in agriculture sectors
prep_path = '/Users/sophiazhang/Documents/Research/RESCUES/secondary_data/ag_lossExtreme/'
cty_pr = pd.read_csv(prep_path + "country_name.csv")

cty_pr.ISONAME.replace({'YUG':'SRB', "MLI":'MLT','TKM':'UGA',},inplace=True)
label_T.ISO.replace({'SUD':'SDN', "SDS":'SSD'},inplace=True)
cty_io = label_T['ISO'].unique().tolist()

# cty_io_set = set(label_T['ISO'].unique().tolist())
# cty_pr_set = set(cty_pr['ISONAME'])

#cty_only_in_pr = cty_pr_set - cty_io_set
# cty_only_in_io = cty_io_set - cty_pr_set

# cty_only_in_pr = list(cty_only_in_pr)
# cty_only_in_io = list(cty_only_in_io)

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
StockMat = StockProdTime * IOZ_C  #(NN,RRNN)
StockObj = StockMat + IOZ_C ##(NN,RRNN)

OrderMat_0 = np.hstack([IOZ_0, IOF_0]) #(RRNN,RRNN+RR) 
OrderMat = OrderMat_0

# ===================== Price / reliability state  =====================
p = np.ones((RRNN,))                      # p^{t-1} state, baseline=1
R_inter = np.ones((RRNN, RRNN))           # reliability used in attractiveness at time t (from t-1 performance)
R_final = np.ones((RRNN, RR))             # same for final links


TT = 35  # 2016–2050

# 2021 Henan floods: national agricultural production shock
lambda_ag = 0.0038855636  # 0.3886%, medium scenario

RUN_FLOOD = True
CROP_SECTOR = 0  # Confirm this is the relevant crop sector

shock_TT = np.zeros((NN, RR, TT))

chn_idx = cty_io.index("CHN")
event_t = 2021 - 2016

if RUN_FLOOD:
    shock_TT[CROP_SECTOR, chn_idx, event_t] = -lambda_ag

# final demand constraints
IOF_TT = np.zeros((RRNN, RR, TT)) # (RRNN,RR,TT)
for i in range(TT):
    IOF_TT[:,:,i] = IOF_0 # 可修改对应SSP需求路径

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
    Shock_Cons = np.zeros((UU, RRNN))
    Shock_Cons[0, :] = shock_TT[:, :, t].reshape(1, -1, order='F') # Shock_Cons = −λ
    IOV_t = IOV_0 * (1 + Shock_Cons) * OverProd

    IOX_t_max = FUNC.Production_max(StockMat, E_CZ, IOV_t, E_VA, IOX_0, NN, mat_key, OverProd)
    IOX_t_max = np.array(IOX_t_max).reshape(1, -1)

    IOX_t = FUNC.Production(StockMat, E_CZ, IOV_t, E_VA, OrderMat_prev, IOX_0, NN, mat_key, OverProd)
    IOX_t = np.array(IOX_t).reshape(1, -1)

    IOX_t_max[0, :] = np.minimum(IOX_t_max, IOX_t_max * (1 + Shock_Cons))
    IOX_t[0, :] = np.minimum(IOX_t, IOX_t * (1 + Shock_Cons))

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
    # Use orders placed in previous period (OrderMat) to fulfill at current t.
    # Case 1: sufficient supply -> fulfill all intermediate orders
    # Case 2: shortage -> proportional rationing by last-period orders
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

    # Name1 = "/Users/sophiazhang/Documents/Research/RESCUES/Results/TechProExtreme/temp/" + scenario +"_order_" +str(t) + ".csv"
    # np.savetxt(Name1, OrderMat, delimiter=",")

    print(np.sum(IOX_t) / np.sum(IOX_0))

    results_save[t,:] = [
        np.sum(IOV_t, axis=1),
        np.sum(IOX_t_max, axis=1),
        np.sum(IOX_t, axis=1), 
        np.sum(x_dis_inter), 
        np.sum(x_dis_final),
        np.sum(StockUse),
        np.sum(StockAdd),
        np.sum(StockMat),
        np.sum(StockGap),
        np.sum(OrderMat[:,RRNN:(RRNN + RR)]),
        np.sum(OrderMat[:, 0:(RRNN)]), 
        np.sum(OrderMat)] 
    
    # store as negative loss
    DirectDamage[t,:] = IOV_0 * shock_TT[:,:,t].reshape(1, -1, order='F')

# Results analysis
SectLossRate = (I_Sum.dot(IOX_TT.T).T - I_Sum.dot(IOX_0.T).T) / (I_Sum.dot(IOX_0.T).T) * 100 # (TT, NN)

ReglIOX = []
for i in range(0, 189):
    cols = IOX_TT[:, i*26:(i+1)*26]
    col_sum = cols.sum(axis=1)
    ReglIOX.append(col_sum[:, np.newaxis])
ReglIOX = np.concatenate(ReglIOX, axis=1) # (TT, RR)

ReglLossRate = (ReglIOX - ReglIOX[0,:]) / ReglIOX[0,:] * 100 # (TT, RR)

DirectDamageSum = np.sum(DirectDamage)

plt.plot(np.sum(IOX_TT, axis=1))

Name2 = "/Users/sophiazhang/Documents/Research/RESCUES/validation/results_with_price/IOX.csv"
np.savetxt(Name2, IOX_TT, delimiter=",")
name3 = "/Users/sophiazhang/Documents/Research/RESCUES/validation/results_with_price/DirectDamage.csv" 
np.savetxt(name3, DirectDamage, delimiter=",")

    
end_time = time.time()
end_clock = datetime.now()
elapsed = end_time - start_time
hours = int(elapsed // 3600)
minutes = int((elapsed % 3600) // 60)
seconds = elapsed % 60
print("End time:", end_clock.strftime("%Y-%m-%d %H:%M:%S"))
print(f"Total running time: {hours} h {minutes} min {seconds:.2f} s")    



# %% Validation diagnostics and loss assessment
# ============================================================
# 1. Basic settings
# ============================================================

years = np.arange(2016, 2016 + TT)

chn_idx = cty_io.index("CHN")
chn_cols = slice(chn_idx * NN, (chn_idx + 1) * NN)

idx_2021 = np.where(years == 2021)[0][0]

output_dir = Path(
    "/Users/sophiazhang/Documents/Research/RESCUES/"
    "validation/results_with_price/"
)
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. Check historical shock inputs
# ============================================================

print("\n=== Non-zero hydroclimate shocks ===")

for t in range(TT):

    active = np.argwhere(
        np.abs(shock_TT[:, :, t]) > 1e-12
    )

    if len(active) > 0:

        print(
            f"Year {years[t]}: "
            f"{len(active)} affected country-sector units"
        )

        for sector, region in active:
            print(
                f"  {cty_io[region]}, "
                f"sector {sector}, "
                f"shock = {shock_TT[sector, region, t]:.6f}"
            )


# ============================================================
# 3. Calculate direct input losses
# ============================================================

baseline_china_va = IOV_0[0, chn_cols].sum()

direct_loss_by_year = -DirectDamage.sum(axis=1)

direct_loss_rate = (
    100 * direct_loss_by_year / baseline_china_va
)

print("\n=== Direct input losses ===")

for t in np.flatnonzero(
    np.abs(direct_loss_by_year) > 1e-12
):
    print(
        f"{years[t]}: "
        f"Direct loss = {direct_loss_by_year[t]:.4f}, "
        f"China VA loss rate = {direct_loss_rate[t]:.6f}%"
    )


# ============================================================
# 4. Validate value-added accounting
# ============================================================

VA_from_EVA = IOX_TT * E_VA_TT
VA_from_balance = IOV_Sum_TT

global_va_eva = VA_from_EVA.sum(axis=1)
global_va_balance = VA_from_balance.sum(axis=1)

va_diff = global_va_eva - global_va_balance

print("\n=== Value-added accounting check ===")

print(f"Maximum absolute difference: {np.max(np.abs(va_diff)):.6f}")

print(
    "Maximum relative difference (%):",
    100 * np.max(
        np.abs(va_diff) /
        np.maximum(np.abs(global_va_balance), 1e-12)
    )
)


# ============================================================
# 5. Calculate China's annual losses
# ============================================================

china_va = VA_from_EVA[:, chn_cols].sum(axis=1)

# Benchmark value added
baseline_china_va = china_va[0]

# Positive value means economic loss
annual_loss = baseline_china_va - china_va

china_annual_loss_rate = (
    annual_loss / baseline_china_va * 100
)


# ============================================================
# 6. Calculate key validation indicators
# ============================================================

# 2021 annual total economic loss
loss_2021 = annual_loss[idx_2021]
loss_rate_2021 = china_annual_loss_rate[idx_2021]

# Cumulative losses over 2021–2050
cumulative_loss = annual_loss[idx_2021:].sum()

# Cumulative losses relative to one baseline year
cumulative_rate = (
    cumulative_loss / baseline_china_va * 100
)

# Mean annual loss rate over 2021–2050
mean_annual_rate = (
    cumulative_rate / len(years[idx_2021:])
)

# 2021 amplification relative to the direct input loss
direct_2021 = direct_loss_by_year[idx_2021]

amplification = (
    loss_2021 / direct_2021
    if direct_2021 > 0 else np.nan
)

print("\n=== Key validation results ===")

print(f"2021 direct input loss rate: {direct_loss_rate[idx_2021]:.6f}%")
print(f"2021 total VA loss rate:    {loss_rate_2021:.6f}%")
print(f"2021 loss amplification:    {amplification:.3f} times")

print(f"Cumulative loss (2021–2050): {cumulative_loss:.4f}")
print(f"Cumulative loss / annual VA: {cumulative_rate:.6f}%")
print(f"Mean annual loss rate:       {mean_annual_rate:.6f}%")


# ============================================================
# 7. Export annual diagnostic results
# ============================================================

validation_results = pd.DataFrame({
    "Year": years,
    "Direct input loss": direct_loss_by_year,
    "Direct input loss rate (%)": direct_loss_rate,
    "China actual VA": china_va,
    "China annual VA loss": annual_loss,
    "China annual VA loss rate (%)": china_annual_loss_rate,
    "Global VA from E_VA": global_va_eva,
    "Global VA from balance": global_va_balance,
    "Global VA difference": va_diff
})

validation_results.to_csv(
    output_dir / "validation_annual_results.csv",
    index=False
)

# Save key summary indicators
validation_summary = pd.DataFrame([{
    "2021 direct input loss rate (%)": direct_loss_rate[idx_2021],
    "2021 total VA loss rate (%)": loss_rate_2021,
    "2021 amplification factor": amplification,
    "Cumulative loss 2021–2050": cumulative_loss,
    "Cumulative loss / annual VA (%)": cumulative_rate,
    "Mean annual loss rate (%)": mean_annual_rate
}])

validation_summary.to_csv(
    output_dir / "validation_summary.csv",
    index=False
)

print("\nValidation diagnostics completed.")

# %%
