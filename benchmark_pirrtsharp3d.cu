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

#define INF 99999999.0
#define DIM_STATE 3
#define MAX_ITER 60000
#define MAX_EDGES 500 //limit max connections for a vertex
#define MAX_CHILDREN 500 //limit max children for a vertex

typedef std::vector<float> vec_float;
typedef std::vector<int> vec_int;
typedef std::vector<vec_float> vec_states;

std::random_device rd;  //Will be used to obtain a seed for the random number engine
std::mt19937_64 gen(rd()); //Standard mersenne_twister_engine seeded with rd()
std::uniform_real_distribution<> uni_dis(0,1);

//structure for cuboid region
struct Region
{
	std::vector<float> center;
	std::vector<float> size;
};

typedef std::vector<struct Region> vec_region;

// motion planning problem data
struct MPP
{
	Region operating_region;
	std::vector<float> xInit_state;
	std::vector<float> xGoal_state;
	std::vector<struct Region> obstacles;
	int dim_state;
	std::vector<float> v_min;
	std::vector<float> v_max;
	int num_obstacles;
	float *gpu_v_min_ob;
	float *gpu_v_max_ob;
};


// Vertex storing information a node in the graph
struct Vertex
{
	int id;
	float c2g_value;
	float h_value;
	int parent_id;
	int old_parent_id;
	int gpu_children[MAX_CHILDREN];
	int gpu_children_size;
	int gpu_outgoing_edges[MAX_EDGES];
	int gpu_outgoing_edges_size;
};

// Graph structure, stored as a vector of Vertices
struct RRG
{
	struct Vertex *gpu_vertices;
	std::vector<vec_float> states;
	float gpu_states[MAX_ITER*DIM_STATE];
	int xInit_id;
	float xInit_c2gvalue;
	float init_bias;
	float local_bias;
	int vertices_end;
	vec_int xInit_list;
	std::vector<int> B;
	vec_int goal_path;
};


//------------------- Vector Operation Functions-----------------
float Norm(vec_float vec)
{
	float norm=0;
	for(int i=0; i<vec.size(); i++)
	{
		norm=norm+(vec[i]*vec[i]);
	}
	return pow(norm,0.5);
}

vec_float subVector(vec_float v1, vec_float v2, int dim_state)
{
	vec_float vec;
	//std :: transform(v1.begin(),v1.end(),v2.begin(),vec.begin(),std::minus<float>());
	for(int i=0;i<v1.size();i++)
	{
		vec.push_back(v1[i]-v2[i]);
	}
	return(vec);
}

vec_float addVector(vec_float v1,vec_float v2,int dim_state)
{
	vec_float vec;
	//std :: transform(v1.begin(),v1.end(),v2.begin(),vec.begin(),std::plus<float>());
	for(int i=0;i<v1.size();i++)
	{
		vec.push_back(v1[i]+v2[i]);
	}
	return(vec);
}

vec_float mulVector(vec_float v,float scalar)
{
	for(int k=0;k<v.size();k++)
	{
		v[k]=v[k]*scalar;
	}
	return(v);
}

void printVector(vec_float vec)
{
	for(int k=0;k<vec.size();k++)
	{
		cout<<vec.at(k)<<",";
	}
	cout<<endl;
}

void printVectorInt(vec_int vec)
{
	for(int k=0;k<vec.size();k++)
	{
		cout<<vec.at(k)<<",";
	}
	cout<<endl;
}

float computeCost(vec_float xFrom_state,vec_float xTo_state,int dim_state)
{
	return Norm(subVector(xFrom_state,xTo_state,dim_state));
}

bool equalVector(vec_float v1,vec_float v2)
{
	bool equal=true;
	for(int k=0;k<v1.size();k++)
	{
		if(v1.at(k)!=v2.at(k))
		{
			equal=false;
			return equal;
		}
	}
	return equal;
}


// Set Obstacles
vec_region loadObstacles(void)
{
	vec_region obstacles;
	Region ob1,ob2,ob3,ob4,ob5,ob6,ob7;

	ob1.center={0,2};
	ob1.size={8.5,1};
	obstacles.push_back(ob1);

	ob2.center={-4,8};
	ob2.size={1,2.5};
	obstacles.push_back(ob2);

	ob3.center={-4,4.5};
	ob3.size={4,2};
	obstacles.push_back(ob3);

	ob4.center={7,3.5};
	ob4.size={2.5,11};
	obstacles.push_back(ob4);

	ob5.center={3,5};
	ob5.size={2.5,2};
	obstacles.push_back(ob5);

	ob6.center={-6,-4};
	ob6.size={3,5};
	obstacles.push_back(ob6);

	ob7.center={3,-5};
	ob7.size={2.5,5};
	obstacles.push_back(ob7);

	return(obstacles);

}

//functions to get and visualize the result/path
vec_states getPath(RRG rrg_data)
{
	vec_states path;
	float minc2g=INF;
	int xState_id;
	int xid;
	cout<<"xinit size:"<<rrg_data.xInit_list.size()<<endl;
	for(int i=0;i<rrg_data.xInit_list.size();i++)
	{
		xid=rrg_data.xInit_list.at(i);
		cout<<"c2g init values:"<<rrg_data.gpu_vertices[xid].c2g_value<<endl;
		if(rrg_data.gpu_vertices[xid].c2g_value<minc2g)		{
			xState_id=xid;
			minc2g=rrg_data.gpu_vertices[xid].c2g_value;
		}
	}

	cout<<"min init val:"<<minc2g<<endl;
	vec_float xState;
	while(xState_id!=0)
	{
		xState=rrg_data.states.at(xState_id);
		path.push_back(xState);
		xState_id=rrg_data.gpu_vertices[xState_id].parent_id;
	}
	path.push_back(rrg_data.states.at(0));
	return path;
}

void writeSolution(vec_states path,RRG rrg_data)
{
	ofstream myfile;
	myfile.open ("solution.txt");
	for(int k=0;k<path.size();k++)
	{
		vec_float xState=path.at(k);
		printVector(xState);
		for(int i=0;i<DIM_STATE;i++)
		{
			myfile<<xState[i]<<",";
		}
		myfile<<endl;
	}
	myfile.close();
	myfile.open ("states.txt");
	for(int k=0;k<rrg_data.states.size();k++)
	{
		vec_float xState=rrg_data.states.at(k);
		int xParent_id=rrg_data.gpu_vertices[k].parent_id;
		vec_float xParent=rrg_data.states.at(xParent_id);
		for(int i=0;i<DIM_STATE;i++)
		{
			myfile<<xState[i]<<",";
		}
		for(int i=0;i<DIM_STATE;i++)
		{
			myfile<<xParent[i]<<",";
		}
		myfile<<endl;
	}
	myfile.close();
}

/*Set the node in the workspace interval*/
vec_float adjInterval(vec_float x_state,MPP mpp_data)
{
	vec_float xAdj_state=x_state;
	for(int i=0;i<DIM_STATE;i++)
	{
		if(x_state.at(i)<mpp_data.v_min.at(i))
		{
			xAdj_state[i]=mpp_data.v_min.at(i);
		}
		else if(x_state.at(i)>mpp_data.v_max.at(i))
		{
			xAdj_state[i]=mpp_data.v_max.at(i);
		}
	}
	return(xAdj_state);
}


// ------------- CUDA Kernels for policy improvement section -------------------

// Among the current neighbhors, check for a better parent
__global__ void cudaPolicyImprove(struct Vertex *device_vertices,int *device_Blist,float* device_states,float* device_delta_J)
{
	// int idx=threadIdx.x+blockDim.x*blockIdx.x;
	int idx=blockIdx.x;
	int xCurr_id=device_Blist[idx];
	float J=device_vertices[xCurr_id].c2g_value;
	int xCurr_parent_id = device_vertices[xCurr_id].parent_id;
	device_vertices[xCurr_id].old_parent_id=xCurr_parent_id;
	int xNeigh_id;
	int *xSucc_list;
	xSucc_list=device_vertices[xCurr_id].gpu_outgoing_edges;
	float xNeigh_state[DIM_STATE],xCurr_state[DIM_STATE];
	float temp_cost,edge_cost;

	for(int k=0;k<DIM_STATE;k++)
	{
		xCurr_state[k]=device_states[xCurr_id*DIM_STATE+k];
	}

	for(int i=0;i<device_vertices[xCurr_id].gpu_outgoing_edges_size;i++)
	{
		xNeigh_id=xSucc_list[i];
		// for(int k=0;k<DIM_STATE;k++)
		// {
		// 	xNeigh_state[k]=device_states[xNeigh_id*DIM_STATE+k];
		// }
		edge_cost=0;
		for(int k=0;k<DIM_STATE;k++)
		{
			edge_cost=edge_cost+pow(device_states[xNeigh_id*DIM_STATE+k]-xCurr_state[k],2);
		}
		edge_cost=pow(edge_cost,0.5);
		temp_cost=edge_cost+device_vertices[xNeigh_id].c2g_value;
		if(J>temp_cost)
		{
			J=temp_cost;
			xCurr_parent_id=xNeigh_id;
		}
	}
	device_vertices[xCurr_id].parent_id=xCurr_parent_id;
	device_delta_J[idx]=abs(device_vertices[xCurr_id].c2g_value-J);
	//printf("idx:%d,delta_J:%f\n",idx,device_delta_J[idx]);
}

// Add the new child vertex in the children list of the new parent
__global__ void cudaChildAdd(struct Vertex *device_vertices,int* device_Blist,int Blist_size)
{
	//int idx=threadIdx.x+blockDim.x*blockIdx.x;
	int idx=blockIdx.x;
	int xCurr_id=device_Blist[idx];
	for(int k=0;k<Blist_size;k++)
	{
		if((device_vertices[device_Blist[k]].parent_id==xCurr_id)&&(device_vertices[device_Blist[k]].parent_id!=device_vertices[device_Blist[k]].old_parent_id))
		{
			if(device_vertices[xCurr_id].gpu_children_size<MAX_CHILDREN)
			{
				device_vertices[xCurr_id].gpu_children[device_vertices[xCurr_id].gpu_children_size]=device_Blist[k];
				device_vertices[xCurr_id].gpu_children_size++;
			}
		}
	}
}

// delete the old child vertex from the children list of the old parent
__global__ void cudaChildDelete(struct Vertex *device_vertices,int* device_Blist,int Blist_size)
{
	//int idx=threadIdx.x+blockDim.x*blockIdx.x;
	int idx=blockIdx.x;
	int xCurr_id=device_Blist[idx];
	for(int i=0;i<Blist_size;i++)
	{
		if((device_vertices[device_Blist[i]].old_parent_id==xCurr_id)&&(device_vertices[device_Blist[i]].old_parent_id!=device_vertices[device_Blist[i]].parent_id))
		{
			for(int k=0;k<device_vertices[xCurr_id].gpu_children_size;k++)
			{
				if(device_vertices[xCurr_id].gpu_children[k]==device_Blist[i])
				{
					for(int j=k;j<device_vertices[xCurr_id].gpu_children_size-1;j++)
					{
						device_vertices[xCurr_id].gpu_children[j]=device_vertices[xCurr_id].gpu_children[j+1];
					}
					device_vertices[xCurr_id].gpu_children_size=device_vertices[xCurr_id].gpu_children_size-1;
					device_vertices[device_Blist[i]].old_parent_id=-1;
					break;
				}
			}
		}
	}
}


__global__ void cudaPolicyEvaluate(struct Vertex *device_vertices,float* device_states,int xParent_id)
{
	int idx=threadIdx.x+blockDim.x*blockIdx.x;
	int xChild_id=device_vertices[xParent_id].gpu_children[idx];

	float xChild_state[DIM_STATE],xParent_state[DIM_STATE];

	float sum=0;

	for(int k=0;k<DIM_STATE;k++)
	{
		xChild_state[k]=device_states[xChild_id*DIM_STATE+k];
		xParent_state[k]=device_states[xParent_id*DIM_STATE+k];
		sum=sum+((xChild_state[k]-xParent_state[k])*(xChild_state[k]-xParent_state[k]));
	}
	sum=pow(sum,0.5);

	device_vertices[xChild_id].c2g_value=sum+device_vertices[xParent_id].c2g_value;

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

RRG PIRRTsharp(MPP mpp_data,RRG rrg_data, int max_iter)
{
	//---------Initialize RRG------------
	Vertex xGoal;
	xGoal.parent_id=0;
	xGoal.gpu_children_size=0;
	xGoal.gpu_outgoing_edges_size=0;
	xGoal.c2g_value=0;
	xGoal.h_value=computeCost(mpp_data.xGoal_state,mpp_data.xInit_state,DIM_STATE);
	//rrg_data=Algorithm :: addVertex(xGoal,rrg_data);

	xGoal.id=rrg_data.vertices_end;
	rrg_data.gpu_vertices[rrg_data.vertices_end]=xGoal;
	rrg_data.states.push_back(mpp_data.xGoal_state);
	for(int i=0;i<DIM_STATE;i++)
	{
		rrg_data.gpu_states[i]=mpp_data.xGoal_state[i];
	}
	rrg_data.vertices_end=rrg_data.vertices_end+1;

	//----------- declare relevant vars --------------
	int Blist_size;
	float xRandom_state[DIM_STATE];
	float edir[DIM_STATE];
	int B_size=0;
	int xNearest_id,local_state_random,local_state_id,no_neighbors,xNear_id,xNew_id,xHead_id;
	int n,xState_id,i,nthreads,nblocks,k;
	vec_float xNearest_state,local_state,xNear_state,xState;
	float urand,x_min,x_max,dist,temp_cost,f_value,c2g_init,vball,d,new_ball_radius,kmul;
	bool collision_check;
	Vertex xNew;


	float delta_J,J_init,temp;
	int xState_parent_id,xState_children_id;
	vec_float xCurr_state,xNeigh_state;
	vec_int xSucc_list,old_parent_children,q,Near_list,B_list,q1,closed_list;
	float x_curr[DIM_STATE];
	float xNew_state[DIM_STATE];

	clock_t t1,t2,t3;

	flann::Index<flann::L2<float>> *flann_ind;
	flann::Matrix<float>data(new float[DIM_STATE],1,DIM_STATE);
	data[0][0]=mpp_data.xGoal_state[0];
	data[0][1]=mpp_data.xGoal_state[1];

	flann_ind=new flann::Index<flann::L2<float>>(data,flann::KDTreeIndexParams(4));
	flann_ind->buildIndex();

	flann::Matrix<int> indices(new int[MAX_EDGES], 1,MAX_EDGES);
	flann::Matrix<float> dists(new float[MAX_EDGES],1,MAX_EDGES);
	flann::Matrix<float> query(new float[DIM_STATE],1,DIM_STATE);

	Vertex *device_vertices;
	float *device_states;
	int *device_Blist;
	float *device_delta_J;

	d=DIM_STATE;

	if(d==2)
	{
		vball=3.1414;
	}
	if(d==3)
	{
		vball=(4/3.)*3.1414;
	}

	//define batch size to decide when to call replanning
	bool replan_flag=false;
	int batch_size=MAX_ITER/10;
	//int batch_size=1000;

	//float num_step=10;
	float steer_length=1.;
	float ball_radius=4*steer_length;
	float gamma=1000;
	float obs_resolution=0.1;
	float epsilon=0.0;

	//----------------------- Main Loop ----------------------------------------
	for(int iter=0; iter<=max_iter; iter++)
	{
		//cout <<"*********iteration*********:"<<iter<<endl;

		// ------------ random point generation --------------
		t1=clock();

		urand = uni_dis(gen);
		//if ((rrg_data.xInit_id==0) && (urand<rrg_data.init_bias))
		if ((urand<rrg_data.init_bias))
		{
			for(i=0;i<DIM_STATE;i++)
			{
				urand = uni_dis(gen);
				xRandom_state[i]=mpp_data.xInit_state[i]+2*urand;
			}
		}
		// else if ((rrg_data.xInit_id!=0)&&((urand>rrg_data.init_bias)&&(urand<rrg_data.init_bias+rrg_data.local_bias))&&rrg_data.goal_path.size()>0)
		// {
    //
		// 	local_state_random =  int(uni_dis(gen)*rrg_data.goal_path.size());
		// 	//cout<<"local_bias point"<<local_state_random<<","<<rrg_data.goal_path.size()<<endl;
		// 	if (local_state_random>=rrg_data.goal_path.size())
		// 	{
		// 		local_state_random=rrg_data.goal_path.size()-1;
		// 	}
		// 	local_state_id = rrg_data.goal_path.at(local_state_random);
		// 	local_state = rrg_data.states.at(local_state_id);
    //
		// 	Region op_region;
		// 	op_region.center=local_state;
		// 	op_region.size={0.5,0.5};
    //
		// 	while (true)
		// 	{
		// 		for(i=0;i<DIM_STATE;i++)
		// 		{
		// 			x_min=op_region.center.at(i)-op_region.size.at(i)/2.;
		// 			x_max=op_region.center.at(i)+op_region.size.at(i)/2.;
		// 			urand = uni_dis(gen);
		// 			xRandom_state[i]=x_min+(x_max-x_min)*urand;
		// 		}
		// 		collision_check=onObstacle(xRandom_state);
    //
		// 		if(!collision_check)
		// 		{
		// 			break;
		// 		}
		// 	}
		// }
		else
		{
			while(true)
			{
				for(i=0;i<DIM_STATE;i++)
				{
					urand = uni_dis(gen);
					xRandom_state[i]=mpp_data.v_min.at(i)+(mpp_data.v_max.at(i)-mpp_data.v_min.at(i))*urand;
				}
				collision_check=onObstacle(xRandom_state);
				if(!collision_check)
				{
					break;
				}
				//cout<<"collision"<<endl;
			}
		}
		//t3=clock();
		//float process_time=float(t3)-float(t1);
		//cout<<"sampling time:"<<process_time<<endl;
		//cout<<"xRandom_state:"<<xRandom_state[0]<<","<<xRandom_state[1]<<","<<xRandom_state[2]<<endl;



		//----------------------- Extend Module -------------------------
		if(rrg_data.xInit_id==0)
		{
			dist =0;
			for(i=0;i<DIM_STATE;i++)
			{
				dist=dist+(xRandom_state[i]-mpp_data.xInit_state[i])*(xRandom_state[i]-mpp_data.xInit_state[i]);
			}
			dist=pow(dist,0.5);
			if (dist<.5)
			{
				/* If within small distance, make current state the init state*/
				for(i=0;i<DIM_STATE;i++)
				{
					xRandom_state[i]=mpp_data.xInit_state[i];
				}
			}
		}
		// Finding nearest neighbor using FLANN
  	for(i=0;i<DIM_STATE;i++)
  	{
  		query[0][i]=xRandom_state[i];
  	}

  	no_neighbors=flann_ind->radiusSearch(query, indices, dists, ball_radius*ball_radius, flann::SearchParams(8));

  	if(no_neighbors==0)
  	{
  		flann_ind->knnSearch(query, indices, dists, 1, flann::SearchParams(8));
  		no_neighbors++;
		}
  	float *np=flann_ind->getPoint(indices[0][0]);
  	//std::cout << "xnearest flann "<<indices[0][0]<<":"<<*np<<","<<*(np+1)<<endl;
		xNearest_id=indices[0][0];
  	xNearest_state=rrg_data.states.at(xNearest_id);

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

		// if state is obstacle free, Initialize the vertex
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
			//cout<<"xSteered:";
			//printVector(xNew_state);

			xNew.id=0;
			xNew.gpu_children_size=0;
			xNew.gpu_outgoing_edges_size=0;
			xNew.h_value=0;
			xNew.c2g_value=0;
			for(i=0;i<DIM_STATE;i++)
			{
				xNew.h_value = xNew.h_value + (xNew_state[i]-mpp_data.xInit_state[i])*(xNew_state[i]-mpp_data.xInit_state[i]);
				xNew.c2g_value = xNew.c2g_value + (xNew_state[i]-xNearest_state[i])*(xNew_state[i]-xNearest_state[i]);
			}
			xNew.h_value=pow(xNew.h_value,0.5);
			xNew.c2g_value=pow(xNew.c2g_value,0.5);
			xNew.c2g_value=xNew.c2g_value+rrg_data.gpu_vertices[xNearest_id].c2g_value;
			xNew.parent_id=xNearest_id;

			for (k=0;k<no_neighbors-1;k++)
			{
				xNear_id=indices[0][k];
				xNear_state=rrg_data.states.at(xNear_id);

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

				if (no_collision)
				{
					temp_cost=0;
					for(i=0;i<DIM_STATE;i++)
					{
						temp_cost=temp_cost+(xNew_state[i]-xNear_state[i])*(xNew_state[i]-xNear_state[i]);
					}
					temp_cost=pow(temp_cost,0.5);
					temp_cost=temp_cost+rrg_data.gpu_vertices[xNear_id].c2g_value;

					if(xNew.c2g_value>temp_cost)
					{
						xNew.c2g_value=temp_cost;
						xNew.parent_id=xNear_id;
						xNew.old_parent_id=xNear_id;
					}
					//xNew.outgoing_edges.push_back(xNear_id);
					if(xNew.gpu_outgoing_edges_size<MAX_EDGES)
					{
						xNew.gpu_outgoing_edges[xNew.gpu_outgoing_edges_size]=xNear_id;
						xNew.gpu_outgoing_edges_size++;
					}
				}
			}

			xNew.id=rrg_data.vertices_end;
			//cout<<"vertices_end:"<<rrg_data.vertices_end<<endl;
			rrg_data.gpu_vertices[rrg_data.vertices_end]=xNew;
			vec_float vec_xNew_state(xNew_state,xNew_state+DIM_STATE);
			rrg_data.states.push_back(vec_xNew_state);
			for(i=0;i<DIM_STATE;i++)
			{
				rrg_data.gpu_states[rrg_data.vertices_end*DIM_STATE+i]=xNew_state[i];
			}
			rrg_data.vertices_end=rrg_data.vertices_end+1;
			// add new point to flann index
			flann::Matrix<float> newpoint(new float[DIM_STATE],1,DIM_STATE);
			for(i=0;i<DIM_STATE;i++)
			{
				newpoint[0][i]=xNew_state[i];
			}
			flann_ind->addPoints(newpoint,2);

			xNew_id=rrg_data.vertices_end-1;
			//rrg_data.gpu_vertices[xNew.parent_id].children.push_back(xNew_id);
			//xNew_parent_id=xNew.parent_id;
			if(rrg_data.gpu_vertices[xNew.parent_id].gpu_children_size<MAX_CHILDREN)
			{
				rrg_data.gpu_vertices[xNew.parent_id].gpu_children[rrg_data.gpu_vertices[xNew.parent_id].gpu_children_size]=xNew_id;
				rrg_data.gpu_vertices[xNew.parent_id].gpu_children_size++;
			}

			if(rrg_data.xInit_id==0)
			{
				bool equal=true;
				for(i=0;i<DIM_STATE;i++)
				{
					if(xNew_state[i]!=mpp_data.xInit_state[i])
					{
						equal=false;
						break;
					}
				}
				if(equal)
				{
					rrg_data.xInit_id=xNew_id;
					cout<<"************************************* found first solution********************:"<<iter<<endl;
				}
			}

			if ((xNew.h_value<0.5)&& (xNew.c2g_value<rrg_data.xInit_c2gvalue))
			{
				rrg_data.xInit_c2gvalue=xNew.c2g_value;
				rrg_data.xInit_list.push_back(xNew_id);
			}

			for(k=0;k<xNew.gpu_outgoing_edges_size;k++)
			{
				xHead_id=xNew.gpu_outgoing_edges[k];
				if(rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges_size<MAX_EDGES)
				{
					rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges[rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges_size]=xNew_id;
					rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges_size++;
				}
			}

			f_value = rrg_data.gpu_vertices[xNew.parent_id].h_value+rrg_data.gpu_vertices[xNew.parent_id].c2g_value;
			//f_value = xNew.h_value+xNew.c2g_value;
			if(rrg_data.xInit_id==0)
			{
				c2g_init=INF;
			}
			else
			{
				c2g_init=rrg_data.gpu_vertices[rrg_data.xInit_id].c2g_value;
			}
			//cout<<"c2ginit:"<<c2g_init<<endl;
			/*promising verteices included for PI procedures*/
			if(f_value<c2g_init)
			{
				//cout<<"blist included:"<<xNew.id<<endl;
				rrg_data.B.push_back(xNew.id);

			}
		}

		/*ball radius calculations*/
		n=rrg_data.vertices_end;
		//new_ball_radius=std::min(steer_length,(float)pow((gamma*log(n)/(n*vball)),(1/d)));
		new_ball_radius=(float)pow((gamma*log(n)/(n*vball)),(1/d));
		// if(new_ball_radius<ball_radius)
		// {
		// 	ball_radius=new_ball_radius;
		// }
		//std::cout << "Bsize:" <<rrg_data.B.size()<< '\n';
		//t2=clock();
		//process_time=float(t2)-float(t3);
		//cout<<"extend time:"<<process_time<<endl;

		if(iter%batch_size==0)
		{
			replan_flag=true; // call the replan module
			//cout<<"******************* sart replanning *********************\n";
		}
		//replan_flag=false;
		if((rrg_data.B.size()>B_size)&& replan_flag)
		{
			B_size=rrg_data.B.size();
			const int STATES_BYTES=rrg_data.vertices_end*DIM_STATE*sizeof(float);
			const int VERTICES_BYTES=rrg_data.vertices_end*sizeof(struct Vertex);
			cudaMalloc((void**) &device_vertices, VERTICES_BYTES);
			cudaMalloc((void**) &device_states, STATES_BYTES);

			//cudaMemcpy(device_vertices, rrg_data.gpu_vertices, VERTICES_BYTES, cudaMemcpyHostToDevice);
			cudaMemcpy(device_states, rrg_data.gpu_states, STATES_BYTES, cudaMemcpyHostToDevice);


			//cout<<"start replanning"<<endl;
			while(true)
			{
				//----- Initialize vars for cuda kernel -------
				float *host_delta_J = new float[rrg_data.B.size()];
				Blist_size=rrg_data.B.size();
				//std::cout << "Bsize:" <<rrg_data.B.size()<< '\n';

				//cout<<endl;
				const int BLIST_BYTES=rrg_data.B.size()*sizeof(int);
				const int DELTAJ_BYTES=rrg_data.B.size()*sizeof(float);
			  cudaMalloc((void**) &device_Blist, BLIST_BYTES);
				cudaMalloc((void**) &device_delta_J, DELTAJ_BYTES);


				cudaMemcpy(device_vertices, rrg_data.gpu_vertices, VERTICES_BYTES, cudaMemcpyHostToDevice);
				// cudaMemcpy(device_states, rrg_data.gpu_states, STATES_BYTES, cudaMemcpyHostToDevice);
			  cudaMemcpy(device_Blist, &rrg_data.B[0], BLIST_BYTES, cudaMemcpyHostToDevice);


				// if(Blist_size<1024)
				// {
				// 	nthreads=Blist_size;
				// 	nblocks=1;
				// }
				// else
				// {
				// 	nblocks=(Blist_size+1023)/1024;
				// 	nthreads=1024;
				// }


				nthreads=1;
				nblocks=Blist_size;

				// Search for better parents
				cudaPolicyImprove<<<nblocks,nthreads>>>(device_vertices,device_Blist,device_states,device_delta_J);

				// if(rrg_data.vertices_end<1024)
				// {
				// 	nthreads=rrg_data.vertices_end-2;
				// 	nblocks=1;
				// }
				// else
				// {
				// 	nblocks=(rrg_data.vertices_end+1022)/1024;
				// 	nthreads=1024;
				// }
				// add/delete vertex (if any) to new/old parent's child list
				cudaChildAdd<<<nblocks,nthreads>>>(device_vertices,device_Blist,Blist_size);
				cudaChildDelete<<<nblocks,nthreads>>>(device_vertices,device_Blist,Blist_size);

				cudaMemcpy(rrg_data.gpu_vertices, device_vertices, VERTICES_BYTES, cudaMemcpyDeviceToHost);
				cudaMemcpy(host_delta_J, device_delta_J, DELTAJ_BYTES, cudaMemcpyDeviceToHost);
				cudaFree(device_Blist);
				cudaFree(device_delta_J);

				thrust::sort(host_delta_J,host_delta_J+rrg_data.B.size());

				if(Blist_size>MAX_ITER)
				{
					std::cout << "some error abort" << '\n';
					break;
				}

				//cout<<"gpu delta_J:"<<host_delta_J[rrg_data.B.size()-1]<<endl;
				delta_J = host_delta_J[rrg_data.B.size()-1];


				// for(i=0;i<rrg_data.B.size();i++)
				// {
				// 	cout<<rrg_data.B[i]<<","<<rrg_data.gpu_vertices[rrg_data.B[i]].parent_id<<endl;
				// }

				//t3=clock();
				//process_time=float(t3)-float(t2);
				//cout<<"replan time:"<<process_time<<endl;
				//cout<<"delta_J:"<<delta_J<<endl;
				if(delta_J<=epsilon)
				{
					break;
				}
				else
				{
					//cout<<"Policy evaluation start"<<endl;

					// find cost to come value to initial vertex
					if(rrg_data.xInit_id==0)
					{
						J_init=INF;
					}
					else
					{
						xState_id=rrg_data.xInit_id;
						J_init=0;
						rrg_data.gpu_vertices[0].c2g_value=0.;
						while(xState_id!=0)
						{
							xState_parent_id=rrg_data.gpu_vertices[xState_id].parent_id;
							temp=0;
							for(k=0;k<DIM_STATE;k++)
							{
								temp=temp + pow(rrg_data.gpu_states[xState_id*DIM_STATE+k]-rrg_data.gpu_states[xState_parent_id*DIM_STATE+k],2);
							}
							temp=pow(temp,0.5);
							J_init=J_init+temp;
							xState_id=xState_parent_id;
						}
					}

					//t2=clock();
					//process_time=float(t2)-float(t3);
					//cout<<"PE1 time:"<<process_time<<endl;

					B_list={0};
					q1={0};
					rrg_data.gpu_vertices[0].c2g_value=0;

					//cudaMemcpy(device_vertices, rrg_data.gpu_vertices, VERTICES_BYTES, cudaMemcpyHostToDevice);
					//cudaMemcpy(device_states, rrg_data.gpu_states, STATES_BYTES, cudaMemcpyHostToDevice);

					// starting from the goal vertex, with c2g_value =0, propogate the edge cost outward
					// to the children, prune the B list to promising vertices
					while(q1.size()>0)
					{
						xState_id=q1.front();
						q1.erase(q1.begin());
						//xState=rrg_data.states.at(xState_id);


							// nblocks=1;
							// nthreads=rrg_data.gpu_vertices[xState_id].gpu_children_size;
							// cout<<"no. children:"<<nthreads<<endl;
							// cudaPolicyEvaluate<<<nblocks,nthreads>>>(device_vertices,device_states, xState_id);

						for(i=0;i<rrg_data.gpu_vertices[xState_id].gpu_children_size;i++)
						{
							xState_children_id=rrg_data.gpu_vertices[xState_id].gpu_children[i];
							temp=0;
							for(k=0;k<DIM_STATE;k++)
							{
								temp=temp + pow(rrg_data.gpu_states[xState_id*DIM_STATE+k]-rrg_data.gpu_states[xState_children_id*DIM_STATE+k],2);
							}
							temp=pow(temp,0.5);
							rrg_data.gpu_vertices[xState_children_id].c2g_value=temp+rrg_data.gpu_vertices[xState_id].c2g_value;
							if(rrg_data.gpu_vertices[xState_id].h_value + rrg_data.gpu_vertices[xState_id].c2g_value < J_init)
							{
								q1.push_back(xState_children_id);
								//cout<<"q1 push_back:"<<xState_children_id<<endl;
								B_list.push_back(xState_children_id);
							}
						}
					}
					//cudaMemcpy(rrg_data.gpu_vertices, device_vertices, VERTICES_BYTES, cudaMemcpyDeviceToHost);
					rrg_data.B = B_list;

					// for(i=0;i<rrg_data.B.size();i++)
					// {
					// 	cout<<rrg_data.B[i]<<","<<rrg_data.gpu_vertices[rrg_data.B[i]].parent_id<<endl;
					// }

					//t3=clock();
					//process_time=float(t3)-float(t2);
					//cout<<"policy eval time:"<<process_time<<endl;
				}
			}
			cudaFree(device_vertices);
			cudaFree(device_states);
		}
		replan_flag=false;
		//t2=clock();
		//process_time=float(t2)-float(t1);
		//cout<<"iteration time:"<<process_time<<endl;
	}
	return(rrg_data);
}


int main()
{
	clock_t t1,t2;
	t1=clock();

	MPP mpp_data;
	mpp_data.dim_state=DIM_STATE;
	mpp_data.xInit_state={0,0,0};
	mpp_data.xGoal_state={0,8,5};
	mpp_data.operating_region.center={0,0,0};
	mpp_data.operating_region.size={20,20,20};
	//mpp_data.obstacles=loadObstacles();
	mpp_data.num_obstacles=mpp_data.obstacles.size();

	float v_min,v_max;
	// environment limits
	for(int i=0;i<DIM_STATE;i++)
	{
		v_min=mpp_data.operating_region.center.at(i)-mpp_data.operating_region.size.at(i)/2.;
		v_max=mpp_data.operating_region.center.at(i)+mpp_data.operating_region.size.at(i)/2.;
		mpp_data.v_min.push_back(v_min);
		mpp_data.v_max.push_back(v_max);
	}

	cout <<"no. of obstacles:"<< mpp_data.obstacles.size()<<endl;

	RRG rrg_data;
	rrg_data.xInit_id=0;
	rrg_data.vertices_end=0;
	rrg_data.init_bias=0.05;
	rrg_data.local_bias=0.1;
	rrg_data.xInit_c2gvalue=INF;
	rrg_data.gpu_vertices=new struct Vertex[MAX_ITER];

	//alg.printParams(rrg_data);

	rrg_data=PIRRTsharp(mpp_data,rrg_data,MAX_ITER);

	t2=clock();
	float process_time=float(t2)-float(t1);
	cout<<"time:"<<process_time<<endl;
	cout<<"no of vertices:"<<rrg_data.states.size()<<endl;
	cout<<"xInit_id:"<<rrg_data.xInit_id<<endl;
	vec_states path = getPath(rrg_data);

	writeSolution(path,rrg_data);

	return 0;
}
