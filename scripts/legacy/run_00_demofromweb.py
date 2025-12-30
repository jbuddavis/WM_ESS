# Import package
from flumy import *

nx      = 250   # Number of grid nodes along Ox
ny      = 200   # Number of grid nodes along Oy
mesh    = 10    # Horizontal grid mesh size: 10m
hmax    = 3     # Maximum channel depth: 3m
ng      = 30    # Required Net-to-Gross: 30%
isbx    = 80    # Required sand bodies extension (medium extension = few meander cutoffs)
verbose = True  # Verbose mode

res = 30                 # Vertical resolution (increase 'res' to get higher resolution)
dz  = hmax / res         # Vertical discretization step (0.1m)
zul = 4 * hmax           # Fill a reservoir of 4 x hmax height (12m)
nz  = int(3 * hmax / dz) # Number of vertical nodes of the resulted block of sediments (9m)

# Launch the simulation
seed = 123456 # Simulation seed
# Create the simulator
flsim = Flumy(nx, ny, mesh, verbose)
# Launch up to zul
success = flsim.launch(seed, hmax, isbx, ng, zul)
if (not success):
    print("Error while running Flumy")
    
fac,grain,age = flsim.getBlock(dz, zb=0 ,nz=nz)

# Display Facies cross-flow section
showSection(fac = fac[50,:,:], size = 8, legend = 1)

# Display Grain Size along-flow section
showSection(grain = grain[:,20,:], size = 8, legend = 1)

# Display Age horizontal slice section
showSection(age = age[:,:,2], size = 8, legend = 1, title = "Age horizontal slice")