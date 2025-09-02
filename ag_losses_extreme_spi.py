# %%
import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.stats import norm

folder = "./pr/CMIP6/"
models = ['ACCESS-ESM1-5', 'ACCESS-CM2', 'BCC-CSM2-MR', 'CAMS-CSM1-0', 'CanESM5', 
          'CMCC-ESM2', 'MRI-ESM2-0', 'NESM3', 'TaiESM1','CAS-ESM2-0', 'FIO-ESM-2-0', 'MIROC6'] 

SSPs = ['ssp126', 'ssp585']

sort = pd.read_csv("./secondary_data/ag_lossExtreme/country_name.csv")


# %% marginal effects from Kotz.,(2022), as obtained from "regression_results/SEP_ag_results.csv"

coeffs_Pt = 1.742252e-05
coeffs_Pt2 = -2.288264e-09
coeffs_Wn = 0.01013389
coeffs_Wn_2 = -0.0586756

for mode in models:
    for ssp in SSPs:
        filename = folder + "pr_Amon_" + mode + "_" + ssp + "_iso.csv" 
        pr = pd.read_csv(filename)

        pr_value = pr.iloc[:, 1:]  # Exclude the 'Country' column

        M = 12
        Y = 40 # model year：2015-2055
        R = pr_value.shape[0]

        country_name = pr.iloc[:, 0]
        years = list(range(2015, 2055))
        months = list(range(1, 13))

        Pr = np.zeros((R, Y, M))
        for i in range(Y):
            for j in range(M):
                Pr[:, i, j] = pr_value.iloc[:, M*(i-1) + j].to_numpy()
                Pr = np.nan_to_num(Pr, nan=0)

        dimnames = [country_name.tolist(), years, months]
        Pr = Pr.view(np.recarray)  # Convert to record array for named dimensions
        Pr.country_name = country_name.tolist()
        Pr.years = years
        Pr.months = months

        m_mean = np.mean(Pr, axis=1) # (181,12)
        a_mean = np.mean(np.sum(Pr, axis=2), axis=1) # (181,)
        m_std = np.std(Pr, axis=1) # (181,12)
        wasp = np.zeros((R,Y))
        for r in range(len(country_name)):
            for y in range(Y):
                wasp[r,y] = np.dot(np.divide((Pr[r,y,:] - m_mean[r,:]),m_std[r,:]), m_mean[r,:]/a_mean[r]) # (181,40)

        #  standardized at a given region over time
        wasp_std = np.std(wasp, axis=1, keepdims=True) # (181, 1)
        std_wasp = wasp / wasp_std   # (181,40)            
        
        # original data in the paper
        #z0_Pt = 1237
        #dydx_Pt = coeffs_Pt + 2 * coeffs_Pt2 * z0_Pt #1.1761354864e-05
        
        #z0_Wn = np.linspace(-0.362,0.362,num=2)
        #dydx_Wn = coeffs_Wn + 2 * coeffs_Wn_2 * z0_Wn # [0.05261502, -0.03234724]
        
        z0_Pt = np.mean(np.sum(Pr, axis=2)) #mean of Pt, 1428.71384416mm
        dydx_Pt = coeffs_Pt + 2 * coeffs_Pt2 * z0_Pt # 1.08839711e-05
        
        z0_Wn = np.linspace(-np.mean(np.std(wasp,axis=1)),np.mean(np.std(wasp,axis=1)),num=2) # mean of WASP, 0.4487
        dydx_Wn = coeffs_Wn + 2 * coeffs_Wn_2 * z0_Wn # [dry. wet] = [ 0.06279497, -0.04252719]

        # Calculate WASP's corresponding Standard Precipitation Index (SPI)

        cdf = np.zeros((wasp.shape[0], wasp.shape[1]))
        SPI = np.zeros((wasp.shape[0], wasp.shape[1]))
        for r in range(wasp.shape[0]):
            # CDF of normal distribution
            cdf[r, :] = norm.cdf(wasp[r, :], loc=0, scale=wasp_std[r,0])
            #Standardized Precipitation Index   (Inverse of CDF)
            SPI[r, :] = st.norm.ppf(cdf[r, :], loc=0, scale=1)  #loc is mean and scale is standard dev.
    
        # categorize the wasp based on the SPI value
        # Find positions where SPI is greater than or equal to 3 （Extreme wet）
        spi_ext_wet = SPI >= 2

        # Use boolean indexing to filter values in wasp based on SPI positions
        wasp_ext_wet = wasp.copy()  # Create a copy to avoid modifying the original array
        wasp_ext_wet[~spi_ext_wet] = 0  # Set values to 0 where SPI is not greater than or equal to 3

        spi_ext_dry = SPI <= -2
        wasp_ext_dry = wasp.copy()
        wasp_ext_dry[~spi_ext_dry] = 0

        spi_ext_com = (SPI >= 2) | (SPI <= -2)
        wasp_ext_com = wasp.copy()
        wasp_ext_com[~spi_ext_com] = 0

        spi_sev_wet = (SPI < 2) & (SPI >= 1.5)
        wasp_sev_wet = wasp.copy()
        wasp_sev_wet[~spi_sev_wet] = 0

        spi_sev_dry = (SPI > -2) & (SPI <= -1.5)
        wasp_sev_dry = wasp.copy()
        wasp_sev_dry[~spi_sev_dry] = 0

        spi_sev_com = ((SPI < 2) & (SPI >= 1.5)) | ((SPI > -2) & (SPI <= -1.5))
        wasp_sev_com = wasp.copy()
        wasp_sev_com[~spi_sev_com] = 0

        spi_mod_wet = (SPI < 1.5) & (SPI >= 1)
        wasp_mod_wet = wasp.copy()
        wasp_mod_wet[~spi_mod_wet] = 0

        spi_mod_dry = (SPI > -1.5) & (SPI <= -1)
        wasp_mod_dry = wasp.copy()
        wasp_mod_dry[~spi_mod_dry] = 0

        spi_mod_com = ((SPI < 1.5) & (SPI >= 1)) | ((SPI > -1.5) & (SPI <= -1))
        wasp_mod_com = wasp.copy()
        wasp_mod_com[~spi_mod_com] = 0


        w_effects = np.zeros((10, R, Y))
        for r in range(len(country_name)):
            for y in range(Y):
                # Total annual precip
                w_effects[0, r, y] = 100 * np.sum(Pr[r, y, :]) * dydx_Pt
                # WASP measure: extreme dry and wet
                w_effects[1, r, y] = 100 * wasp_ext_dry[r, y] * dydx_Wn[0] 
                w_effects[2, r, y] = 100 * wasp_ext_wet[r, y] * dydx_Wn[1]
                # WASP measure: severe dry and wet
                w_effects[3, r, y] = 100 * wasp_sev_dry[r, y] * dydx_Wn[0] 
                w_effects[4, r, y] = 100 * wasp_sev_wet[r, y] * dydx_Wn[1]
                # WASP measure: moderate dry and wet
                w_effects[5, r, y] = 100 * wasp_mod_dry[r, y] * dydx_Wn[0] 
                w_effects[6, r, y] = 100 * wasp_mod_wet[r, y] * dydx_Wn[1]

                # WASP measure: compound extreme dry and wet
                if  wasp_ext_com[r, y] < 0:
                    w_effects[7, r, y] = 100 * wasp_ext_com[r, y] * dydx_Wn[0] 
                elif wasp_ext_com[r, y] > 0:
                    w_effects[7, r, y] = 100 * wasp_ext_com[r, y] * dydx_Wn[1] 
                else:
                    w_effects[7, r, y] = 0 
                
                # WASP measure: compound severe dry and wet
                if  wasp_sev_com[r, y] < 0:
                    w_effects[8, r, y] = 100 * wasp_sev_com[r, y] * dydx_Wn[0] 
                elif wasp_sev_com[r, y] > 0:
                    w_effects[8, r, y] = 100 * wasp_sev_com[r, y] * dydx_Wn[1] 
                else:
                    w_effects[8, r, y] = 0 

                # WASP measure: compound moderate dry and wet
                if  wasp_mod_com[r, y] < 0:
                    w_effects[9, r, y] = 100 * wasp_mod_com[r, y] * dydx_Wn[0] 
                elif wasp_mod_com[r, y] > 0:
                    w_effects[9, r, y] = 100 * wasp_mod_com[r, y] * dydx_Wn[1] 
                else:
                    w_effects[9, r, y] = 0 


        SPI = pd.DataFrame(SPI, index=country_name, columns=years)
        wasp = pd.DataFrame(wasp, index=country_name, columns=years)

        pt_losses = pd.DataFrame(w_effects[0, :, :], index=country_name, columns=years)
        w_losses_ext_dry = pd.DataFrame(w_effects[1, :, :], index=country_name, columns=years)
        w_losses_ext_wet = pd.DataFrame(w_effects[2, :, :], index=country_name, columns=years)
        w_losses_sev_dry = pd.DataFrame(w_effects[3, :, :], index=country_name, columns=years)
        w_losses_sev_wet = pd.DataFrame(w_effects[4, :, :], index=country_name, columns=years)
        w_losses_mod_dry = pd.DataFrame(w_effects[5, :, :], index=country_name, columns=years)
        w_losses_mod_wet = pd.DataFrame(w_effects[6, :, :], index=country_name, columns=years)
        w_losses_ext_com = pd.DataFrame(w_effects[7, :, :], index=country_name, columns=years)
        w_losses_sev_com = pd.DataFrame(w_effects[8, :, :], index=country_name, columns=years)
        w_losses_mod_com = pd.DataFrame(w_effects[9, :, :], index=country_name, columns=years)

        # save results to csv  re-order the data by country name in ascending order 
        SPI = SPI.sort_index()
        wasp = wasp.sort_index()
        pt_losses = pt_losses.sort_index()
        w_losses_ext_dry = w_losses_ext_dry.sort_index()
        w_losses_ext_wet = w_losses_ext_wet.sort_index()
        w_losses_sev_dry = w_losses_sev_dry.sort_index()
        w_losses_sev_wet = w_losses_sev_wet.sort_index()
        w_losses_mod_dry = w_losses_mod_dry.sort_index()
        w_losses_mod_wet = w_losses_mod_wet.sort_index()
        w_losses_ext_com = w_losses_ext_com.sort_index()
        w_losses_sev_com = w_losses_sev_com.sort_index()
        w_losses_mod_com = w_losses_mod_com.sort_index()

        SPI.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        wasp.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        pt_losses.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_ext_dry.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_ext_wet.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_sev_dry.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_sev_wet.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_mod_dry.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_mod_wet.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_ext_com.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_sev_com.insert(0, 'ISONAME', sort['ISONAME'].tolist())
        w_losses_mod_com.insert(0, 'ISONAME', sort['ISONAME'].tolist())

        path1 ="./pr/results/"
        SPI.to_csv(path1 + "SPI_" + mode + "_" + ssp + ".csv",index=True, index_label="Country")
        wasp.to_csv(path1 + "wasp_" + mode + "_" + ssp + ".csv",index=True, index_label="Country")

        path2 ="./secondary_data/ag_lossExtreme/"
        #pt_losses.to_csv(path2 + "pt_losses_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_ext_dry.to_csv(path2 + "w_losses_nExtreme_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_ext_wet.to_csv(path2 + "w_losses_pExtreme_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_ext_com.to_csv(path2 + "w_losses_comExtreme_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_sev_dry.to_csv(path2 + "w_losses_nSevere_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_sev_wet.to_csv(path2 + "w_losses_pSevere_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_sev_com.to_csv(path2 + "w_losses_comSevere_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_mod_dry.to_csv(path2 + "w_losses_nModerate_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_mod_wet.to_csv(path2 + "w_losses_pModerate_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")
        w_losses_mod_com.to_csv(path2 + "w_losses_comModerate_" + mode + "_" + ssp + "_ag.csv",index=True, index_label="Country")

#########################################################################################################################################


#%% calculate average
path = './secondary_data/ag_lossExtreme/'
models = ['ACCESS-ESM1-5', 'ACCESS-CM2', 'BCC-CSM2-MR', 'CAMS-CSM1-0', 'CanESM5', 
          'CMCC-ESM2', 'MRI-ESM2-0', 'NESM3', 'TaiESM1', 'CAS-ESM2-0', 'FIO-ESM-2-0', 'MIROC6'] # total 12 

types = ["pExtreme", "nExtreme","comExtreme", "pSevere", "nSevere","comSevere", "pModerate", "nModerate", "comModerate"]
ssp = ["ssp126", "ssp585"]

def process_scenario(types, ssp):
    scenario_set = [f"{types}_{model}_{ssp}" for model in models]
    temp = np.zeros((181, 40, len(scenario_set)))
    result = np.zeros((181, 40))

    for s, scenario in enumerate(scenario_set):
        data = pd.read_csv(path + f"w_losses_{scenario}_ag.csv")
        data.set_index(["Country", "ISONAME"], inplace=True)
        temp[:, :, s] = data.values
    result[:, :] = np.mean(temp, axis=2)
    result = pd.DataFrame(result, index=sort['Country'], columns=range(2015, 2055))
    result.insert(loc=0, column='ISONAME', value=sort['ISONAME'].tolist())
    result.to_csv(path + f'w_losses_{types}_{ssp}_ag.csv', index=True)

for type in types:
    for ss in ssp:
        process_scenario(type, ss)
# %%
