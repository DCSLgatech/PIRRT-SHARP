#include <stdio.h>

#define DIM_STATE 2

__global__ void childKernel(int *a)
{
  *a=*a+1+DIM_STATE;
  printf("a in child:%d\n",*a);
  //printf("in child ");
}

__global__ void parentKernel(int *a)
{
  // launch child
  printf("a in parent:%d\n",*a);
  childKernel<<<1,1>>>(a);
  if (cudaSuccess != cudaGetLastError()) {
  return;
  }
  // wait for child to complete
  if (cudaSuccess != cudaDeviceSynchronize()) {
  return;
  }
  //printf("World! \n");
}

int main(int argc, char *argv[])
{
  // launch parent
  int *da;
  int ha=5;
  cudaMalloc((void**)&da, sizeof(int));
  cudaMemcpy(da, &ha, sizeof(int), cudaMemcpyHostToDevice);
  parentKernel<<<1,1>>>(da);

  if (cudaSuccess != cudaGetLastError()) {
    return 1;
  }
  // wait for parent to complete
  if (cudaSuccess != cudaDeviceSynchronize()) {
    return 2;
  }
  cudaMemcpy(&ha, da, sizeof(int), cudaMemcpyDeviceToHost);
  printf("a back:%d\n",ha);
  return 0;
}
