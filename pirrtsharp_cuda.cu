#include <iostream>
#include <vector>
#include <limits>
#include <random>
#include <cmath>
#include <algorithm>
#include <functional>
#include <fstream>
#include <time.h>
#include <flann/flann.hpp>
#include <thrust/sort.h>

using namespace std;
using namespace flann;


#define INF 99999999.00 	//define a 'large' number
#define DIM_STATE 2 		//dimensions of problem
#define MAX_ITER 40000 		// run the problem for # of iterations
#define MAX_EDGES 500 		//limit max connections for a vertex
#define MAX_CHILDREN 500 	//limit max children for a vertex


typedef std::vector<float> vec_float;
typedef std::vector<int> vec_int;
typedef std::vector<vec_float> vec_states;

std::random_device rd;  //Will be used to obtain a seed for the random number engine
std::mt19937_64 gen(rd()); //Standard mersenne_twister_engine seeded with rd()
std::uniform_real_distribution<> uni_dis(0,1);


// Vertex storing information a node in the graph
struct Vertex
{
	int id;
	float c2g_value;
	float h_value;
	int parent_id;
	int old_parent_id;
	int outgoing_edges[MAX_EDGES];
	float edge_cost[MAX_EDGES];
	int outgoing_edges_size;
};

// ------------- CUDA Kernels for policy improvement section -------------------

// Among the current neighbhors, check for a better parent
__global__ void cudaPolicyImprove(struct Vertex *device_vertices,int *device_Blist,float* device_states,float* device_delta_J)
{
	int idx=threadIdx.x+blockDim.x*blockIdx.x;
	int xCurr_id=device_Blist[idx];
	float J=device_vertices[xCurr_id].c2g_value;
	int xCurr_parent_id = device_vertices[xCurr_id].parent_id;
	device_vertices[xCurr_id].old_parent_id=xCurr_parent_id;
	int xNeigh_id;
	int *xSucc_list;
	xSucc_list=device_vertices[xCurr_id].outgoing_edges;
	float xNeigh_state[DIM_STATE],xCurr_state[DIM_STATE];
	float temp_cost,edge_cost;

	for(int k=0;k<DIM_STATE;k++)
	{
		xCurr_state[k]=device_states[xCurr_id*DIM_STATE+k];
	}

	for(int i=0;i<device_vertices[xCurr_id].outgoing_edges_size;i++)
	{
		xNeigh_id=xSucc_list[i];
		for(int k=0;k<DIM_STATE;k++)
		{
			xNeigh_state[k]=device_states[xNeigh_id*DIM_STATE+k];
		}
		edge_cost=0;
		for(int k=0;k<DIM_STATE;k++)
		{
			edge_cost=edge_cost+(xNeigh_state[k]-xCurr_state[k])*(xNeigh_state[k]-xCurr_state[k]);
		}
		edge_cost=powf(edge_cost,0.5);
		temp_cost=edge_cost+device_vertices[xNeigh_id].c2g_value;
		if(J>temp_cost)
		{
			J=temp_cost;
			xCurr_parent_id=xNeigh_id;
			device_vertices[xCurr_id].parent_id=xNeigh_id;
		}
	}
	device_delta_J[idx]=fabsf(device_vertices[xCurr_id].c2g_value-J);
	// if(device_delta_J[idx]>0.00001)
	// {
	// 	printf("idx:%d,xCurr_id:%d,delta_J:%f\n",idx,xCurr_id,device_delta_J[idx]);
	// }
}





// Check of the given point is on obstacle
bool onObstacle(float *xState)
{

	if((xState[0]>=-8.5/2.) && (xState[0]<=8.5/2.) && (xState[1]>=2-1/2.) && (xState[1]<=2+1/2.))
	{
		return true;
	}

	if((xState[0]>=-4-1/2.)&& (xState[0]<=-4+1/2.) && (xState[1]>=8-2.5/2.) && (xState[1]<=8+2.5/2.))
	{
		return true;
	}

	if((xState[0]>=-4-4/2.) && (xState[0]<=-4+4/2.) && (xState[1]>=4.5-2/2.) && (xState[1]<=4.5+2/2.))
	{
		return true;
	}

	if((xState[0]>=7-2.5/2.) && (xState[0]<=7+2.5/2.) && (xState[1]>=3.5-11/2.) && (xState[1]<=3.5+11/2.))
	{
		return true;
	}

	if((xState[0]>=3-2.5/2.) && (xState[0]<=3+2.5/2.) && (xState[1]>=5-2/2.) && (xState[1]<=5+2/2.))
	{
		return true;
	}

	if((xState[0]>=-6-3/2.) && (xState[0]<=-6+3/2.) && (xState[1]>=-4-5/2.) && (xState[1]<=-4+5/2.))
	{
		return true;
	}

	if((xState[0]>=3-2.5/2.) && (xState[0]<=3+2.5/2.) && (xState[1]>=-5-5/2.) && (xState[1]<=-5+5/2.))
	{
		return true;
	}

	return(false);
}


void PIRRTsharp(float *xInit_state,float *xGoal_state)
{

	// ----------------------- Environment limits -------------------------------------------

	float operating_region_center[DIM_STATE]={0,0};
	float operating_region_size[DIM_STATE]={20,20};

	float v_min[DIM_STATE],v_max[DIM_STATE];
	// environment limits
	for(int i=0;i<DIM_STATE;i++)
	{
		v_min[i]=operating_region_center[i]-operating_region_size[i]/2.;
		v_max[i]=operating_region_center[i]+operating_region_size[i]/2.;
	}

	//-----------------------------------Declare RRG variables----------------------------------------
	Vertex *rrg_vertices;
	rrg_vertices=new struct Vertex[MAX_ITER+2];
	float rrg_states[MAX_ITER*DIM_STATE+2];
	int rrg_vertices_end=0;
	int rrg_xInit_id=0;
	float rrg_init_bias=0.05;
	float rrg_local_bias=0.1;
	float rrg_xInit_c2gvalue=INF;
	vec_int rrg_xInit_list;
	std::vector<int> rrg_B;
	vec_int goal_path;

	//-----------------------------------Initialize RRG variables----------------------------------------

	Vertex xGoal;
	xGoal.parent_id=0;
	xGoal.outgoing_edges_size=0;
	xGoal.c2g_value=0;
	xGoal.h_value=0;
	for(int j=0;j<DIM_STATE;j++)
	{
		xGoal.h_value=xGoal.h_value+pow(xInit_state[j]-xGoal_state[j],2);
	}
	xGoal.h_value=pow(xGoal.h_value,0.5);
	xGoal.id=rrg_vertices_end;
	rrg_vertices[rrg_vertices_end]=xGoal;
	for(int i=0;i<DIM_STATE;i++)
	{
		rrg_states[i]=xGoal_state[i];
	}
	rrg_vertices_end=rrg_vertices_end+1;

	//---------------------------------- declare relevant vars ---------------------------------
	int Blist_size,xCurr_id;
	float xRandom_state[DIM_STATE];
	float edir[DIM_STATE];
	int B_size=0;
	int xNearest_id,local_state_random,local_state_id,no_neighbors,xNear_id,xNew_id,xHead_id,xNeigh_id;
	int n,xState_id,i,nthreads,nblocks,k;
	vec_float local_state,vec_xState;
	float urand,x_min,x_max,dist,temp_cost,f_value,c2g_init,vball,d,new_ball_radius,kmul,edge_cost;
	bool collision_check,inclusion_check;
	int *xSucc_list;
	Vertex xNew;

	float delta_J,J_init,temp,J,J_old;
	int xState_parent_id,xState_children_id;
	float xCurr_state[DIM_STATE],xNeigh_state[DIM_STATE];
	vec_int old_parent_children,q,Near_list,B_list,q1,closed_list;
	float x_curr[DIM_STATE];
	float xNew_state[DIM_STATE],xNearest_state[DIM_STATE],xNear_state[DIM_STATE],xState[DIM_STATE];


	//----------------------------------- FLANN variables --------------------------------------

	flann::Index<flann::L2<float>> *flann_ind;
	flann::Matrix<float>data(new float[DIM_STATE],1,DIM_STATE);
	data[0][0]=xGoal_state[0];
	data[0][1]=xGoal_state[1];
	flann_ind=new flann::Index<flann::L2<float>>(data,flann::KDTreeIndexParams(4));
	flann_ind->buildIndex();
	flann::Matrix<int> indices(new int[MAX_EDGES], 1,MAX_EDGES);
	flann::Matrix<float> dists(new float[MAX_EDGES],1,MAX_EDGES);
	flann::Matrix<float> query(new float[DIM_STATE],1,DIM_STATE);

	Vertex *device_vertices;
	float *device_states;
	int *device_Blist;
	float *device_delta_J;

	if(DIM_STATE==2)
	{
		vball=3.1414;
	}
	if(DIM_STATE==3)
	{
		vball=(4/3.)*3.1414;
	}
	if(DIM_STATE==6)
	{
		vball=pow(3.1414,3)/6.;
	}

	//define batch size to decide when to call replanning
	bool replan_flag=false;
	int batch_size=1;

	//--------------------------- RRT parameters --------------------------------
	float steer_length=1.;					// range or step size
	float ball_radius=1.7*steer_length;		// radius for rewiring
	float gamma=1000;
	float obs_resolution=0.1;				// for obs checking
	float epsilon=0.00001;					// DP convergence param



	//----------------------- Main Loop ------------------------------------------

	// Execute RRT# for MAX_ITER number of iterations
	for(int iter=0; iter<=MAX_ITER; iter++)
	{
		cout <<"*********iteration*********:"<<iter<<endl;

		B_size=rrg_B.size();

		// ----------------------- random point generation ---------------------- //

		// Goal Bias with small probab
		if ((urand<rrg_init_bias))
		{
			for(i=0;i<DIM_STATE;i++)
			{
				urand = uni_dis(gen);
				xRandom_state[i]=xInit_state[i]+1*urand;
			}
		}

		// else randomly generate a point
		else
		{
			while(true)
			{
				for(i=0;i<DIM_STATE;i++)
				{
					urand = uni_dis(gen);
					xRandom_state[i]=v_min[i]+(v_max[i]-v_min[i])*urand;
				}
				collision_check=onObstacle(xRandom_state);
				if(!collision_check)
				{
					break;
				}
				//cout<<"collision"<<endl;
			}
		}
		// -----------------------------------------------------------------------------//

		//------------------------------- Extend Module --------------------------------//
		if(rrg_xInit_id==0)
		{
			dist =0;
			for(i=0;i<DIM_STATE;i++)
			{
				dist=dist+(xRandom_state[i]-xInit_state[i])*(xRandom_state[i]-xInit_state[i]);
			}
			dist=pow(dist,0.5);
			if (dist<.5)
			{
				/* If within small distance, make current state the init state*/
				for(i=0;i<DIM_STATE;i++)
				{
					xRandom_state[i]=xInit_state[i];
				}
			}
		}

		// Finding nearest neighbor using FLANN
  	for(i=0;i<DIM_STATE;i++)
  	{
  		query[0][i]=xRandom_state[i];
  	}

  	no_neighbors=flann_ind->radiusSearch(query, indices, dists, ball_radius*ball_radius, flann::SearchParams(16));

  	if(no_neighbors==0)
  	{
  		no_neighbors=flann_ind->knnSearch(query, indices, dists, std::min(rrg_vertices_end,2), flann::SearchParams(16));
		}
		//cout<<"no neighbors"<<no_neighbors<<endl;
  	float *np=flann_ind->getPoint(indices[0][0]);
  	//std::cout << "xnearest flann "<<indices[0][0]<<":"<<*np<<","<<*(np+1)<<endl;
		xNearest_id=indices[0][0];
		for(i=0;i<DIM_STATE;i++)
		{
			xNearest_state[i]=rrg_states[xNearest_id*DIM_STATE+i];
		}

		dist=0;
		for(i=0;i<DIM_STATE;i++)
		{
			edir[i]=xRandom_state[i]-xNearest_state[i];
			dist=dist+edir[i]*edir[i];
		}
		dist=pow(dist,0.5);
		for(i=0;i<DIM_STATE;i++)
		{
			edir[i]=edir[i]/dist;
		}

		bool no_collision=true;
		for(kmul=0.0;kmul<=min(steer_length,dist);kmul=kmul+obs_resolution)
		{
			for(i=0;i<DIM_STATE;i++)
			{
				x_curr[i]=kmul*edir[i]+xNearest_state[i];
			}
			if(onObstacle(x_curr))
			{
				no_collision=false;
				break;
			}
		}

		// if state is obstacle free, Initialize the vertex for inclusion
		if (no_collision)
		{
			if(dist<=steer_length)
			{
				for(i=0;i<DIM_STATE;i++)
				{
					xNew_state[i]=xRandom_state[i];
				}
			}
			else
			{
				for(i=0;i<DIM_STATE;i++)
				{
					xNew_state[i]=steer_length*edir[i]+xNearest_state[i];
				}
			}

			xNew.id=rrg_vertices_end;
			xNew.outgoing_edges_size=0;
			xNew.h_value=0;
			edge_cost=0;
			for(i=0;i<DIM_STATE;i++)
			{
				xNew.h_value = xNew.h_value + (xNew_state[i]-xInit_state[i])*(xNew_state[i]-xInit_state[i]);
				edge_cost = edge_cost + (xNew_state[i]-xNearest_state[i])*(xNew_state[i]-xNearest_state[i]);
			}
			xNew.h_value=pow(xNew.h_value,0.5);
			edge_cost=pow(edge_cost,0.5);
			xNew.c2g_value=edge_cost+rrg_vertices[xNearest_id].c2g_value;
			xNew.parent_id=xNearest_id;

			if(rrg_vertices[xNearest_id].outgoing_edges_size<MAX_EDGES)
			{
				xNew.outgoing_edges[xNew.outgoing_edges_size]=xNearest_id;
				xNew.edge_cost[xNew.outgoing_edges_size]=edge_cost;
				xNew.outgoing_edges_size++;

				rrg_vertices[xNearest_id].outgoing_edges[rrg_vertices[xNearest_id].outgoing_edges_size]=xNew.id;
				rrg_vertices[xNearest_id].edge_cost[rrg_vertices[xNearest_id].outgoing_edges_size]=edge_cost;
				rrg_vertices[xNearest_id].outgoing_edges_size++;
			}

			//--------------- neighbor check ---------------------
			for (k=1;k<no_neighbors;k++)
			{
				//cout<<"k:"<<k<<"no_neighbors:"<<no_neighbors<<endl;
				xNear_id=indices[0][k];
				for(i=0;i<DIM_STATE;i++)
				{
					xNear_state[i]=rrg_states[xNear_id*DIM_STATE+i];
				}
				//xNear_state=rrg_states.at(xNear_id);

				dist=0;
				for(i=0;i<DIM_STATE;i++)
				{
					edir[i]=xNear_state[i]-xNew_state[i];
					dist=dist+edir[i]*edir[i];
				}
				dist=pow(dist,0.5);
				for(i=0;i<DIM_STATE;i++)
				{
					edir[i]=edir[i]/dist;
				}

				bool no_collision=true;
				for(kmul=0.0;kmul<=dist;kmul=kmul+obs_resolution)
				{
					for(i=0;i<DIM_STATE;i++)
					{
						x_curr[i]=kmul*edir[i]+xNew_state[i];
					}
					if(onObstacle(x_curr))
					{
						no_collision=false;
						break;
					}
				}
				// if no collision, make the edge connection with the neighbor
				if (no_collision)
				{
					edge_cost=0;
					for(i=0;i<DIM_STATE;i++)
					{
						edge_cost=edge_cost+(xNew_state[i]-xNear_state[i])*(xNew_state[i]-xNear_state[i]);
					}
					edge_cost=pow(edge_cost,0.5);
					temp_cost=edge_cost+rrg_vertices[xNear_id].c2g_value;

					if(xNew.c2g_value>temp_cost)
					{
						xNew.c2g_value=temp_cost;
						xNew.parent_id=xNear_id;
						xNew.old_parent_id=xNear_id;
					}
					//xNew.outgoing_edges.push_back(xNear_id);
					if((xNew.outgoing_edges_size<MAX_EDGES)&&(rrg_vertices[xNear_id].outgoing_edges_size<MAX_EDGES))
					{
						xNew.outgoing_edges[xNew.outgoing_edges_size]=xNear_id;
						xNew.edge_cost[xNew.outgoing_edges_size]=edge_cost;
						xNew.outgoing_edges_size++;

						rrg_vertices[xNear_id].outgoing_edges[rrg_vertices[xNear_id].outgoing_edges_size]=xNew.id;
						rrg_vertices[xNear_id].edge_cost[rrg_vertices[xNear_id].outgoing_edges_size]=edge_cost;
						rrg_vertices[xNear_id].outgoing_edges_size++;
					}
				}
			}

			if(xNew.outgoing_edges_size>0)
			{

				rrg_vertices[rrg_vertices_end]=xNew;

				for(i=0;i<DIM_STATE;i++)
				{
					rrg_states[rrg_vertices_end*DIM_STATE+i]=xNew_state[i];
				}
				rrg_vertices_end=rrg_vertices_end+1;
				// add new point to flann index
				flann::Matrix<float> newpoint(new float[DIM_STATE],1,DIM_STATE);
				for(i=0;i<DIM_STATE;i++)
				{
					newpoint[0][i]=xNew_state[i];
				}
				flann_ind->addPoints(newpoint,2);

				if(rrg_xInit_id==0)
				{
					bool equal=true;
					for(i=0;i<DIM_STATE;i++)
					{
						if(xNew_state[i]!=xInit_state[i])
						{
							equal=false;
							break;
						}
					}
					if(equal)
					{
						cout<<"************************ first solution found ******************:"<<iter<<endl;
						rrg_xInit_id=xNew.id;
					}
				}

				if ((xNew.h_value<0.5)&& (xNew.c2g_value<rrg_xInit_c2gvalue))
				{
					rrg_xInit_c2gvalue=xNew.c2g_value;
					rrg_xInit_list.push_back(xNew.id);
				}

				f_value = rrg_vertices[xNew.parent_id].h_value+rrg_vertices[xNew.parent_id].c2g_value;

				if(rrg_xInit_id==0)
				{
					c2g_init=INF;
				}
				else
				{
					c2g_init=rrg_vertices[rrg_xInit_id].c2g_value;
				}

				// --- promising verteices included for PI procedures ---
				if(f_value<c2g_init)
				{
					rrg_B.push_back(xNew.id);
				}
			}
		}

		/*ball radius calculations*/
		new_ball_radius=pow( 2*(1+(1/DIM_STATE)) * (pow(v_max[0]-v_min[0],DIM_STATE)/vball) * (log(rrg_vertices_end)/rrg_vertices_end),1/(float)DIM_STATE );
		//new_ball_radius=std::min(steer_length,(float)pow((gamma*log(n)/(n*vball)),(1/d)));
		new_ball_radius=std::min(steer_length,new_ball_radius);
		if(new_ball_radius<ball_radius)
		{
			ball_radius=new_ball_radius;
		}
		cout<<"ball_radius:"<<ball_radius<<endl;

		if(iter%batch_size==0)
		{
			replan_flag=true; // call the replan module
		}
		//replan_flag=false;

		//-------------------------------- Replanning module -------------------------------------------
		// Policy Iteration module: Policy Improvement and Policy evaluation

		if((rrg_B.size()>B_size)&& replan_flag)
		{
			cout<<"start replanning"<<endl;
			// ------------------- policy Improvement module --------------------
			const int STATES_BYTES=rrg_vertices_end*DIM_STATE*sizeof(float);
			const int VERTICES_BYTES=rrg_vertices_end*sizeof(struct Vertex);
			cudaMalloc((void**) &device_vertices, VERTICES_BYTES);
			cudaMalloc((void**) &device_states, STATES_BYTES);

			//cudaMemcpy(device_vertices, rrg_data.gpu_vertices, VERTICES_BYTES, cudaMemcpyHostToDevice);
			cudaMemcpy(device_states, rrg_states, STATES_BYTES, cudaMemcpyHostToDevice);

			// check for better parent
			while(true)
			{
				//----- Initialize vars for cuda kernel -------
				B_size=rrg_B.size();
				cout<<"blist size:"<<B_size<<endl;
				float *host_delta_J = new float[B_size];

				const int BLIST_BYTES=B_size*sizeof(int);
				const int DELTAJ_BYTES=B_size*sizeof(float);
			  cudaMalloc((void**) &device_Blist, BLIST_BYTES);
				cudaMalloc((void**) &device_delta_J, DELTAJ_BYTES);

				cudaMemcpy(device_vertices, rrg_vertices, VERTICES_BYTES, cudaMemcpyHostToDevice);
				// cudaMemcpy(device_states, rrg_data.gpu_states, STATES_BYTES, cudaMemcpyHostToDevice);
			  cudaMemcpy(device_Blist, &rrg_B[0], BLIST_BYTES, cudaMemcpyHostToDevice);

				nthreads=1;
				nblocks=B_size;
				// Search for better parents
				cudaPolicyImprove<<<nblocks,nthreads>>>(device_vertices,device_Blist,device_states,device_delta_J);

				cudaMemcpy(rrg_vertices, device_vertices, VERTICES_BYTES, cudaMemcpyDeviceToHost);
				cudaMemcpy(host_delta_J, device_delta_J, DELTAJ_BYTES, cudaMemcpyDeviceToHost);
				cudaFree(device_Blist);
				cudaFree(device_delta_J);

				thrust::sort(host_delta_J,host_delta_J+B_size);

				if(Blist_size>MAX_ITER)
				{
					std::cout << "some error abort" << '\n';
					break;
				}

				delta_J = host_delta_J[B_size-1];
				cout<<"delta_J:"<<delta_J<<endl;

				delete [] host_delta_J;

				// if no change after rewiring, break
				if(delta_J<=epsilon)
				{
					break;
				}

				//--------------------- Policy evaluation  module ----------------------------------
				else
				{
					// find cost to come value to initial vertex
					if(rrg_xInit_id==0)
					{
						J_init=INF;
					}
					else
					{
						xState_id=rrg_xInit_id;
						J_init=0;
						rrg_vertices[0].c2g_value=0.;
						q1={xState_id};
						while(xState_id!=0)
						{
							xState_parent_id=rrg_vertices[xState_id].parent_id;
							q1.push_back(xState_parent_id);
							temp=0;
							for(k=0;k<DIM_STATE;k++)
							{
								temp=temp + pow(rrg_states[xState_id*DIM_STATE+k]-rrg_states[xState_parent_id*DIM_STATE+k],2);
							}
							temp=pow(temp,0.5);
							J_init=J_init+temp;
							xState_id=xState_parent_id;
						}
					}
					goal_path=q1;

					B_list={0};
					q1={0};
					rrg_vertices[0].c2g_value=0;

					// starting from the goal vertex, with c2g_value =0, propogate the edge cost outward
					// to the children, prune the rrg_B list to promising rrg_vertices
					while(q1.size()>0)
					{
						xState_id=q1.front();
						q1.erase(q1.begin());
						//xState=rrg_states.at(xState_id);
						xSucc_list=rrg_vertices[xState_id].outgoing_edges;
						inclusion_check=rrg_vertices[xState_id].h_value + rrg_vertices[xState_id].c2g_value < J_init;

						for(i=0;i<rrg_vertices[xState_id].outgoing_edges_size;i++)
						{
							//cout<<"xState_id:"<<xState_id<<"xNeigh_id:"<<rrg_vertices[xState_id].outgoing_edges[i]<<endl;
							xNeigh_id=xSucc_list[i];
							if(rrg_vertices[xNeigh_id].parent_id==xState_id)
							{
								rrg_vertices[xNeigh_id].c2g_value=rrg_vertices[xState_id].edge_cost[i]+rrg_vertices[xState_id].c2g_value;

								if(inclusion_check)
								{
									q1.push_back(xNeigh_id);
									//cout<<"q1 push_back:"<<xState_children_id<<endl;
									B_list.push_back(xNeigh_id);
								}
							}
						}
					}
					rrg_B = B_list;
				}
			}
			cudaFree(device_vertices);
			cudaFree(device_states);
		}
		replan_flag=false;
	}

	// planner fail condition: if goal node is not present in the Graph
	if(rrg_xInit_id==0)
	{
		std::cout << "no solution found" << '\n';
		return;
	}

	// ---------------------------  Find  the solution ------------------------------------

	cout<<"\ntotal no. of vertices:"<<rrg_vertices_end<<endl;

	vec_states path;
	float minc2g=INF;
	int xid;
	cout<<"xinit size:"<<rrg_xInit_list.size()<<endl;
	for(i=0;i<rrg_xInit_list.size();i++)
	{
		xid=rrg_xInit_list.at(i);
		cout<<"c2g init values:"<<rrg_vertices[xid].c2g_value<<endl;
		if(rrg_vertices[xid].c2g_value<minc2g)
		{
			xState_id=xid;
			minc2g=rrg_vertices[xid].c2g_value;
		}
	}

	cout<<"min init val:"<<minc2g<<endl;

	cout<<"\n************calculating path *************"<<endl;

	ofstream myfile;
	myfile.open ("solution.txt");

	while(true)
	{

		for(i=0;i<DIM_STATE;i++)
		{
			vec_xState.push_back(rrg_states[xState_id*DIM_STATE+i]);

			if(i==DIM_STATE-1)
			{
				cout<<rrg_states[xState_id*DIM_STATE+i];
				myfile<<rrg_states[xState_id*DIM_STATE+i];
			}
			else
			{
				cout<<rrg_states[xState_id*DIM_STATE+i]<<",";
				myfile<<rrg_states[xState_id*DIM_STATE+i]<<",";
			}
		}
		cout<<endl;
		myfile<<endl;

		if (xState_id==0)
		{
			break;
		}

		path.push_back(vec_xState);
		xState_id=rrg_vertices[xState_id].parent_id;
	}
	myfile.close();

	// ---------------------------  Write the solution to file ----------------------------------

	cout<<"\nwriting rrg_states to file:"<<endl;

	myfile.open ("states.txt");
	// float xState[DIM_STATE];
	float xParent[DIM_STATE];
	int xParent_id;


	for(int k=0;k<rrg_vertices_end-1;k++)
	{
		for(i=0;i<DIM_STATE;i++)
		{
			xState[i]=rrg_states[k*DIM_STATE+i];
			myfile<<xState[i]<<",";
		}
		xParent_id=rrg_vertices[k].parent_id;
		for(int i=0;i<DIM_STATE;i++)
		{
			xParent[i]=rrg_states[xParent_id*DIM_STATE+i];
			if(i==DIM_STATE-1)
			{
				myfile<<xParent[i];
			}
			else
			{
				myfile<<xParent[i]<<",";
			}
		}
		myfile<<endl;
	}
	myfile.close();
	//return(rrg_data);
}


int main()
{
	clock_t t1,t2;
	t1=clock();

	// -------------------- Init and Goal state ---------------------------------------------
	float xInit_state[DIM_STATE]={0,0};
	float xGoal_state[DIM_STATE]={0,8};

	PIRRTsharp(xInit_state,xGoal_state);

	t2=clock();
	float process_time=float(t2)-float(t1);
	cout<<"time:"<<process_time<<endl;

	return 0;
}
