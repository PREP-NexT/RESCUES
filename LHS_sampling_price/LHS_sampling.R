#### sampling_design_generation.R

#Generating experimental designs for sensitivity/robustness analysis

#latin hypercube: a "space-filling" design that "smartly" chooses points to 
#sample within the range of inputs. Has some randomness. (But you can set the 
#seed to avoid that)

# see documents at: https://cran.r-project.org/web/packages/lhs/lhs.pdf

library(lhs)

exp_dir <- "/Users/sophiazhang/Documents/Research/RESCUES/LHS_sampling_price/"

design_info_file <- file.path(exp_dir, "exp_design_LHS_template.csv")

design_info <- read.csv(design_info_file)
stopifnot(c("variables", "defaults", "to_vary_LHS")%in%names(design_info))
all_vars <- design_info$variables
vars_to_vary_LHS <- all_vars[design_info$to_vary_LHS==1]

gen_LHS <- TRUE #LHS
points_for_LHS <- "default" #"default" will do points=n dims, or specify integer

#Latin hypercube:
use_optimum_LHS <- FALSE  #Optimum results in slightly better space-filling, but 
#can take a long time to generate and or crash
#if(gen_LHS)
#Get Latin hypercube bounds:

#to compute depending on the number of runs and number of dimensions.
#options are TRUE, FALSE, and maybe a future option of auto. 

seedLHS <- TRUE
LHSseed <- 1.23456789 #If using randomLHS, can set the seed to reproduce same design for testing purposes.

################################################################################
#### 
#### Latin hypercube
####
################################################################################

if(gen_LHS){
  
  #All values grabbed as part of design_info, so make sure the file that's 
  #reading in accurately reflects the design you want!
  
  #Defaults values:
  defaults_vec <- design_info$defaults
  names(defaults_vec) <- design_info$variables
  
  #Specify the subset for LHS:
  vars_to_vary_LHS <- design_info$variables[which(design_info$to_vary_LHS==1)]
  #NB: using which() is robust to whether the non-1 values are NA or not.
  n_dims <- length(vars_to_vary_LHS)
  
  if(points_for_LHS=="default"){
    n_points <- length(vars_to_vary_LHS)
  } else {
    n_points <- points_for_LHS 
  }
  
  n_points <- 100
  
  #Now actually create the components:
  #### LHS:
  if(use_optimum_LHS){
    theLHS_norm <- optimumLHS(n=n_points, k=n_dims, maxSweeps=2, eps=.1, verbose=FALSE)
  } else {
    if(seedLHS){ #May be able to drop this construct and just feed preserveDraw
      set.seed(LHSseed)
      theLHS_norm <- randomLHS(n=n_points, k=n_dims, preserveDraw=seedLHS)
    } else {
      theLHS_norm <- randomLHS(n=n_points, k=n_dims)
    }
  }
  
  #Convert to data frame and align names:
  theLHS_norm <- as.data.frame(theLHS_norm)
  names(theLHS_norm) <- vars_to_vary_LHS
  
  #Now scale to bounds as identified in exp_design_file
  theLHS <- theLHS_norm
  theLHS[] <- NA #Just to make diagnosis of failed population of cells easier.
  for(i in vars_to_vary_LHS){
    lb <- design_info$LHS_lower_bound[design_info$variables==i]
    ub <- design_info$LHS_upper_bound[design_info$variables==i]
    theLHS[,i] <- lb + theLHS_norm[, i]*(ub-lb)
  }
  
  
  full_design <- rbind(defaults_vec, theLHS)
  full_design <- cbind(run_num=0:nrow(theLHS), full_design)
  
  export_name <- "exp_design_LHS.csv"
  write.csv(full_design, file=paste(exp_dir, export_name, sep="/"), row.names=FALSE)
  
}

