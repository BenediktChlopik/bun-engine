// Just enough CUDA types and functions to compile the host logic of ggml-cuda's fusion.cu with g++ (see count_launches.py). Nothing here computes.
#pragma once
#include <cstdint>
#include <cstddef>
#define __device__
#define __host__
#define __global__
#define __constant__ const
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(x) alignas(x)
#define __cdecl
#define CUDART_VERSION 12040
struct float2{float x,y;}; struct float4{float x,y,z,w;}; struct int2{int x,y;}; struct int4{int x,y,z,w;}; struct uint2{unsigned x,y;};struct uint4{unsigned x,y,z,w;}; struct uchar4{unsigned char x,y,z,w;};
struct uint3{unsigned x,y,z;}; struct int3{int x,y,z;}; struct float3{float x,y,z;};
struct dim3{unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
typedef int cudaError_t; enum{cudaSuccess=0};
typedef void* cudaStream_t; typedef void* cudaEvent_t; typedef void* cudaGraph_t; typedef void* cudaGraphExec_t; typedef void* cudaGraphNode_t;
enum{cudaStreamNonBlocking=1,cudaEventDisableTiming=2,cudaFuncAttributeMaxDynamicSharedMemorySize=0};
inline const char* cudaGetErrorString(int){return "";}
template<class...A> int cudaStreamCreateWithFlags(A...){return 0;}
template<class...A> int cudaEventCreateWithFlags(A...){return 0;}
template<class...A> int cudaEventDestroy(A...){return 0;}
template<class...A> int cudaGraphExecDestroy(A...){return 0;}
template<class...A> int cudaFuncSetAttribute(A...){return 0;}
template<class...A> int cudaMalloc(A...){return 0;}
inline void __syncwarp(){} inline void __trap(){}

#include <cmath>
inline float2 make_float2(float x,float y){return {x,y};} inline float3 make_float3(float x,float y,float z){return {x,y,z};} inline float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
inline uchar4 make_uchar4(unsigned a,unsigned b,unsigned c,unsigned d){return {(unsigned char)a,(unsigned char)b,(unsigned char)c,(unsigned char)d};}
static uint3 threadIdx,blockIdx; static dim3 blockDim,gridDim;
inline unsigned __ballot_sync(unsigned,int){return 0;} inline int __popc(unsigned){return 0;} inline int __popcll(unsigned long long){return 0;}
inline int __all_sync(unsigned,int){return 0;} inline int __any_sync(unsigned,int){return 0;} inline int __ffs(int){return 0;} inline int __clz(int){return 0;}
inline void __syncthreads(){}
inline int __dp4a(int,int,int){return 0;} inline float fminf_(float a,float){return a;}
template<class T> T __shfl_xor_sync(unsigned,T a,int,int=0){return a;} template<class T> T __shfl_up_sync(unsigned,T a,int,int=0){return a;} template<class T> T __shfl_sync(unsigned,T a,int,int=0){return a;} template<class T> T __shfl_down_sync(unsigned,T a,int,int=0){return a;}
template<class T> T min(T a,T b){return a<b?a:b;} template<class T> T max(T a,T b){return a>b?a:b;}
inline float __saturatef(float a){return a;} inline float rsqrtf_(float a){return a;}
template<class T> T __ldg(const T*p){return *p;}
#define __builtin_assume(x)
inline uint3 make_uint3(unsigned a,unsigned b,unsigned c){return {a,b,c};} inline uint2 make_uint2(unsigned a,unsigned b){return {a,b};} inline int2 make_int2(int a,int b){return {a,b};} inline int4 make_int4(int a,int b,int c,int d){return {a,b,c,d};}
inline unsigned __umulhi(unsigned,unsigned){return 0;} template<class...A> int __byte_perm(A...){return 0;} template<class...A> int __vcmpne4(A...){return 0;} template<class...A> int __vsub4(A...){return 0;} template<class...A> int __vsubss4(A...){return 0;}
struct cudaLaunchAttribute{int id; union{int programmaticStreamSerializationAllowed;}val;}; struct cudaLaunchConfig_t{dim3 gridDim,blockDim;size_t dynamicSmemBytes;cudaStream_t stream;cudaLaunchAttribute*attrs;int numAttrs;}; enum{cudaLaunchAttributeProgrammaticStreamSerialization}; template<class...A> int cudaLaunchKernelEx(A...){return 0;} template<class...A> int cudaLaunchKernel(A...){return 0;}
typedef int CUresult; enum{CUDA_SUCCESS=0}; inline int cuGetErrorString(int,const char**s){*s="";return 0;}
typedef int cublasStatus_t; enum{CUBLAS_STATUS_SUCCESS=0,CUBLAS_TF32_TENSOR_OP_MATH=0}; typedef void* cublasHandle_t; typedef int cublasComputeType_t; typedef int cudaDataType_t;
inline const char* cublasGetStatusString(int){return "";}
template<class...A> int cublasCreate(A...){return 0;} template<class...A> int cublasSetMathMode(A...){return 0;} template<class...A> int cublasSetStream(A...){return 0;} template<class...A> int cublasSetWorkspace(A...){return 0;}
typedef void* cublasLtHandle_t; template<class...A> int cublasLtCreate(A...){return 0;}
struct __half{unsigned short x; __half()=default; __half(float){} operator float()const{return 0;}}; typedef __half half; struct __half2{half x,y;}; typedef __half2 half2;
inline float2 __half22float2(half2){return {};} inline half2 make_half2(half,half){return {};} inline half2 __float22half2_rn(float2){return {};} inline float __half2float(half){return 0;} inline half __float2half(float){return {};}
inline half2 __hmax2(half2 a,half2){return a;} inline half __hmax(half a,half){return a;} inline half2 __hadd2(half2 a,half2){return a;} inline half __low2half(half2 a){return a.x;} inline half __high2half(half2 a){return a.y;}
inline float __low2float(half2){return 0;} inline float __high2float(half2){return 0;}
struct __nv_bfloat16{unsigned short x; __nv_bfloat16()=default; __nv_bfloat16(float){} operator float()const{return 0;}}; typedef __nv_bfloat16 nv_bfloat16; struct __nv_bfloat162{nv_bfloat16 x,y;}; typedef __nv_bfloat162 nv_bfloat162;
inline nv_bfloat16 __float2bfloat16(float){return {};} inline float __bfloat162float(nv_bfloat16){return 0;} inline nv_bfloat162 make_bfloat162(nv_bfloat16,nv_bfloat16){return {};} inline float2 __bfloat1622float2(nv_bfloat162){return {};}
struct __nv_fp8_e4m3{unsigned char __x; __nv_fp8_e4m3()=default; __nv_fp8_e4m3(float){} operator float()const{return 0;}};
struct __nv_fp8x2_e4m3{unsigned short __x; operator half2()const{return {};}}; enum{__NV_SATFINITE,__NV_E4M3};
typedef unsigned char __nv_fp8_storage_t; typedef unsigned short __nv_fp8x2_storage_t;
template<class...A> unsigned char __nv_cvt_float_to_fp8(A...){return 0;} template<class...A> unsigned short __nv_cvt_float2_to_fp8x2(A...){return 0;} template<class...A> __half2 __nv_cvt_fp8x2_to_halfraw2(A...){return {};} template<class...A> __half __nv_cvt_fp8_to_halfraw(A...){return {};}
