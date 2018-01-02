# PIRRTsharp_standalone

Parellelized PI-RRT# implementation using CUDA, No OMPL structures used

Dependences:
1. FLANN: library for nearest neighbors https://www.cs.ubc.ca/research/flann/
2. CUDA

Compilation:
clone the pirrtsharp_cuda.cu and compile using  'nvcc --std=c++11'. Run the executable to obtain the results text file. 
Visualize the path by running the python plotpath.py file

Brief Overiew of PI-RRT# algorithm implementation: Algorithm starts from goal vertex and reaches initial vertex

Sampling: Uniform, rejection sampling with local and goal bias

Obstacle detection: This implementation uses only cuboid type obstacles. This geometry is exploited for obstacle detection

Nearest Neighbor: Using FLANN-radius search

Following two replanning modules are executed after a batch of samples is added

Policy improvement:Iterates over all the vertices in the 'promising vertices list'
For each vertex, loop over its neighbor is executed to search for a better parent vertex, that would lead to lower
cost to come. If such a parent, different from the current parent is found, then the vertex is added to the children
list of the new parent and deleted from the children list of the old parent.
This is the main parallelizable module, achieved using three CUDA kernels namely for searching better parent,adding new child and deleting old child

Policy Evaluation: Value of initial vertex is found and used to generating next promising vertices list. 
The edge cost is propogated starting from goal vertex (with cost to come 0)





