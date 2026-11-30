::
:: windows script to create a single header with OpenCL 
:: kernels defined as variables
:: @author Daniel Ayres
:: @author Aaron Darling
:: 
cd ..\..\..\libhmsbeagle\GPU\kernels
echo #define STATE_COUNT 4 > kernels4.cl
type ..\GPUImplDefs.h >> kernels4.cl
type kernelsAll.cu >> kernels4.cl
type kernels4.cu >> kernels4.cl
type kernels4Derivatives.cu >> kernels4.cl
type kernelsAdjoint4.cu >> kernels4.cl

FOR %%G IN (16 32 48 64 80 128 192 256) DO (

echo #define STATE_COUNT %%G> kernels%%G.cl
type ..\GPUImplDefs.h >> kernels%%G.cl
type kernelsAll.cu >> kernels%%G.cl
type kernelsX.cu >> kernels%%G.cl
type kernelsXDerivatives.cu >> kernels%%G.cl
type kernelsAdjoint.cu >> kernels%%G.cl

)

echo #define STATE_COUNT 4 > kernels_dp_4.cl
echo #define DOUBLE_PRECISION>> kernels_dp_4.cl
type ..\GPUImplDefs.h >> kernels_dp_4.cl
type kernelsAll.cu >> kernels_dp_4.cl
type kernels4.cu >> kernels_dp_4.cl
type kernels4Derivatives.cu >> kernels_dp_4.cl
type kernelsAdjoint4.cu >> kernels_dp_4.cl

FOR %%G IN (16 32 48 64 80 128 192 256) DO (

echo #define STATE_COUNT %%G> kernels_dp_%%G.cl
echo #define DOUBLE_PRECISION>> kernels_dp_%%G.cl
type ..\GPUImplDefs.h >> kernels_dp_%%G.cl
type kernelsAll.cu >> kernels_dp_%%G.cl
type kernelsX.cu >> kernels_dp_%%G.cl
type kernelsXDerivatives.cu >> kernels_dp_%%G.cl
type kernelsAdjoint.cu >> kernels_dp_%%G.cl

) 

set OUTFILE="BeagleOpenCL_kernels.h"

echo // auto-generated header file with OpenCL kernels code > %OUTFILE%

echo #ifndef __BeagleOpenCL_kernels__ >> %OUTFILE%
echo #define __BeagleOpenCL_kernels__ >> %OUTFILE%

FOR %%G IN (4 16 32 48 64 80 128 192 256) DO (

..\..\..\project\beagle-vs-2019-wix\bin2c.exe -p 0 -st -n KERNELS_STRING_SP_%%G kernels%%G.cl >> %OUTFILE%
..\..\..\project\beagle-vs-2019-wix\bin2c.exe -p 0 -st -n KERNELS_STRING_DP_%%G kernels_dp_%%G.cl >> %OUTFILE%

del kernels%%G.cl
del kernels_dp_%%G.cl

)

echo #endif 	// __BeagleOpenCL_kernels__ >> %OUTFILE%
