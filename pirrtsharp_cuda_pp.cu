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
#define DIM_STATE 2
#define MAX_ITER 2500
#define MAX_EDGES 60 //limit max connections for a vertex
#define MAX_CHILDREN 60 //limit max children for a vertex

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
	struct Vertex gpu_vertices[2500];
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
		myfile<<xState[0]<<","<<xState[1]<<endl;
	}
	myfile.close();
	myfile.open ("states.txt");
	for(int k=0;k<rrg_data.states.size();k++)
	{
		vec_float xState=rrg_data.states.at(k);
		int xParent_id=rrg_data.gpu_vertices[k].parent_id;
		vec_float xParent=rrg_data.states.at(xParent_id);
		myfile<<xState[0]<<","<<xState[1]<<","<<xParent[0]<<","<<xParent[1]<<endl;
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
	int idx=threadIdx.x+blockDim.x*blockIdx.x;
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
		for(int k=0;k<DIM_STATE;k++)
		{
			xNeigh_state[k]=device_states[xNeigh_id*DIM_STATE+k];
		}
		edge_cost=0;
		for(int k=0;k<DIM_STATE;k++)
		{
			edge_cost=edge_cost+(xNeigh_state[k]-xCurr_state[k])*(xNeigh_state[k]-xCurr_state[k]);
		}
		edge_cost=pow(edge_cost,0.5);
		temp_cost=edge_cost+device_vertices[xNeigh_id].c2g_value;
		if(J>temp_cost)
		{
			J=temp_cost;
			xCurr_parent_id=xNeigh_id;
			device_vertices[xCurr_id].parent_id=xNeigh_id;
		}
	}
	device_delta_J[idx]=abs(device_vertices[xCurr_id].c2g_value-J);
}

// Add the new child vertex in the children list of the new parent
__global__ void cudaChildAdd(struct Vertex *device_vertices,int* device_Blist,int Blist_size)
{
	int idx=threadIdx.x+blockDim.x*blockIdx.x;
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
	int idx=threadIdx.x+blockDim.x*blockIdx.x;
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


/* Class that holds all the PI RRT# functions */
class Algorithm
{
public:

	float num_step;
	float steer_length;
	float ball_radius;
	float gamma;

	void printParams(RRG rrg_data)
	{
		cout <<"no. of steps:" << num_step <<endl ;
		cout <<"steer length::" << steer_length <<endl ;
		cout <<"ball radius:" << ball_radius <<endl ;
		cout <<"gamma:" << gamma <<endl ;
		cout << rrg_data.xInit_id;
	}

	/*Initialize the vertex to a new state*/
	Vertex Initialize(vec_float xNew_state)
	{
		Vertex xNew;
		xNew.id=0;
		xNew.c2g_value=INF;
		xNew.h_value=0;
		xNew.parent_id=0;
		xNew.gpu_children_size=0;
		xNew.gpu_outgoing_edges_size=0;
		return(xNew);
	}
	// Check of the given point is on obstacle

	bool onObstacle(vec_float x_state,MPP mpp_data)
	{
		bool collision;
		for(int k=0;k<mpp_data.num_obstacles;k++)
		{
			collision=true;
			for(int i=0;i<DIM_STATE;i++)
			{
				collision = collision && (mpp_data.gpu_v_min_ob[k*DIM_STATE+i] <= x_state[i]) && (x_state[i] <= mpp_data.gpu_v_max_ob[k*DIM_STATE+i]);
			}
			if(collision==true)
			{
				return(collision);
			}
		}
		collision=false;
		return(collision);
	}

	// check for obstacles between given two points
	bool obstacleFree(vec_float xInit_state,vec_float xFinal_state,MPP mpp_data,float num_step)
	{
		bool no_collision=true;
		vec_float edir=subVector(xFinal_state,xInit_state,DIM_STATE);
		float dist=Norm(edir);
		edir=mulVector(edir,1/dist);
		float step_size=dist/num_step;
		vec_float x_curr(DIM_STATE,0);
		for(int k=1;k<num_step;k++)
		{
			for(int i=0;i<DIM_STATE;i++)
			{
				x_curr[i]=k*step_size*edir[i]+xInit_state[i];
			}
			if(Algorithm:: onObstacle(x_curr,mpp_data))
			{
				no_collision=false;
				return no_collision;
			}
		}
		return no_collision;
	}

	/*Steer functtion */
	vec_float Steer(vec_float xFrom_state,vec_float xTo_state,float steer_length,int dim_state)
	{
		vec_float xSteered;
		vec_float edir=subVector(xFrom_state,xTo_state,dim_state);
		float dist=Norm(edir);
		if(dist<=steer_length)
		{
			xSteered=xFrom_state;
		}
		else
		{
			edir=mulVector(edir,1/dist);
			xSteered=mulVector(edir,steer_length);
			xSteered=addVector(xSteered,xTo_state,dim_state);
		}
		return(xSteered);
	}


	RRG PIRRTsharp(MPP mpp_data,RRG rrg_data, int max_iter)
	{
		//---------Initialize RRG------------
		Vertex xGoal;
		xGoal=Algorithm :: Initialize(mpp_data.xGoal_state);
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
		int B_size,Blist_size;
		vec_float xRandom_state (DIM_STATE,0.);

		int xNearest_id,local_state_random,local_state_id,no_neighbors,xNear_id,xNew_id,xHead_id;
		int n,xState_id,i,nthreads,nblocks,k;
		vec_float xNearest_state,local_state,xNear_state,xState;
		float urand,x_min,x_max,dist,temp_cost,f_value,c2g_init,vball,d,new_ball_radius,kmul;
		bool collision_check;
		Vertex xNew;
		float epsilon=0.001;

		float delta_J,J_init,J_xState,step_size;
		int xState_parent_id;
		vec_float xCurr_state,xNeigh_state,edir;
		vec_int xSucc_list,old_parent_children,q,Near_list,B_list,q1,closed_list;
		vec_float x_curr (DIM_STATE,0.);
		vec_float xNew_state (DIM_STATE,0.);

		clock_t t1,t2,t3;

		flann::Index<flann::L2<float>> *flann_ind;
		flann::Matrix<float>data(new float[DIM_STATE],1,DIM_STATE);
		data[0][0]=mpp_data.xGoal_state[0];
		data[0][1]=mpp_data.xGoal_state[1];

		flann_ind=new flann::Index<flann::L2<float>>(data,flann::KDTreeIndexParams(4));
		flann_ind->buildIndex();

		flann::Matrix<int> indices(new int[150], 1,150);
		flann::Matrix<float> dists(new float[150],1,150);
		flann::Matrix<float> query(new float[DIM_STATE],1,DIM_STATE);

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
		int batch_size=1;

		//----------------------- Main Loop ----------------------------------------
		for(int iter=0; iter<=max_iter; iter++)
		{
			cout <<"*********iteration*********:"<<iter<<endl;

			// ------------ random point generation --------------
			t1=clock();
			//xRandom_state = Algorithm :: generateRandomState(mpp_data,rrg_data);
			urand = uni_dis(gen);
			//if ((rrg_data.xInit_id==0) && (urand<rrg_data.init_bias))
			if ((urand<rrg_data.init_bias))
			{
				xRandom_state=mpp_data.xInit_state;
			}
			else if ((rrg_data.xInit_id!=0)&&((urand>rrg_data.init_bias)&&(urand<rrg_data.init_bias+rrg_data.local_bias))&&rrg_data.goal_path.size()>0)
			{

				local_state_random =  int(uni_dis(gen)*rrg_data.goal_path.size());
				//cout<<"local_bias point"<<local_state_random<<","<<rrg_data.goal_path.size()<<endl;
				if (local_state_random>=rrg_data.goal_path.size())
				{
					local_state_random=rrg_data.goal_path.size()-1;
				}
				local_state_id = rrg_data.goal_path.at(local_state_random);
				local_state = rrg_data.states.at(local_state_id);

				Region op_region;
				op_region.center=local_state;
				op_region.size={0.5,0.5};

				while (true)
				{
					for(i=0;i<DIM_STATE;i++)
					{
						x_min=op_region.center.at(i)-op_region.size.at(i)/2.;
						x_max=op_region.center.at(i)+op_region.size.at(i)/2.;
						urand = uni_dis(gen);
						xRandom_state[i]=x_min+(x_max-x_min)*urand;
					}
					collision_check=Algorithm :: onObstacle(xRandom_state,mpp_data);

					if(!collision_check)
					{
						break;
					}
				}
			}
			else
			{
				while(true)
				{
					for(i=0;i<DIM_STATE;i++)
					{
						urand = uni_dis(gen);
						xRandom_state[i]=mpp_data.v_min.at(i)+(mpp_data.v_max.at(i)-mpp_data.v_min.at(i))*urand;
					}
					collision_check=Algorithm :: onObstacle(xRandom_state,mpp_data);
					if(!collision_check)
					{
						break;
					}
				}
			}
			t3=clock();
			float process_time=float(t3)-float(t1);
			cout<<"sampling time:"<<process_time<<endl;

			B_size=rrg_data.B.size();

			//----------------------- Extend Module -------------------------
			if(rrg_data.xInit_id==0)
			{
				dist = Norm(subVector(xRandom_state,mpp_data.xInit_state,DIM_STATE));
				if (dist<.5)
				{
					/* If within small distance, make current state the init state*/
					xRandom_state=mpp_data.xInit_state;
				}
			}
			// Finding nearest neighbor using FLANN
	  	for(i=0;i<DIM_STATE;i++)
	  	{
	  		query[0][i]=xRandom_state[i];
	  	}

	  	no_neighbors=flann_ind->radiusSearch(query, indices, dists, ball_radius*ball_radius, flann::SearchParams(32));

	  	if(no_neighbors==0)
	  	{
	  		flann_ind->knnSearch(query, indices, dists, 1, flann::SearchParams(32));
	  		no_neighbors++;
			}
	  	float *np=flann_ind->getPoint(indices[0][0]);
	  	//std::cout << "xnearest flann "<<indices[0][0]<<":"<<*np<<","<<*(np+1)<<endl;
			xNearest_id=indices[0][0];
	  	xNearest_state=rrg_data.states.at(xNearest_id);

			edir=subVector(xRandom_state,xNearest_state,DIM_STATE);
			dist=Norm(edir);
			edir=mulVector(edir,1/dist);
			bool no_collision=true;
			for(kmul=0.1;kmul<=min(steer_length,dist);kmul=kmul+0.1)
			{
				for(i=0;i<DIM_STATE;i++)
				{
					x_curr[i]=kmul*edir[i]+xNearest_state[i];
				}
				if(Algorithm:: onObstacle(x_curr,mpp_data))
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
					xNew_state=xRandom_state;
				}
				else
				{
					for(i=0;i<DIM_STATE;i++)
					{
						xNew_state[i]=steer_length*edir[i]+xNearest_state[i];
					}
				}
				cout<<"xSteered:";
				printVector(xNew_state);

				xNew=Algorithm :: Initialize(xNew_state);
				xNew.h_value=computeCost(mpp_data.xInit_state,xNew_state,DIM_STATE);
				xNew.c2g_value=rrg_data.gpu_vertices[xNearest_id].c2g_value + computeCost(xNew_state,xNearest_state,DIM_STATE);
				xNew.parent_id=xNearest_id;

				for (int k=0;k<no_neighbors-1;k++)
				{
					xNear_id=indices[0][k];
					xNear_state=rrg_data.states.at(xNear_id);
					if (Algorithm:: obstacleFree(xNew_state,xNear_state,mpp_data,num_step))
					{
						temp_cost=computeCost(xNew_state,xNear_state,DIM_STATE) + rrg_data.gpu_vertices[xNear_id].c2g_value;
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
				cout<<"vertices_end:"<<rrg_data.vertices_end<<endl;
				rrg_data.gpu_vertices[rrg_data.vertices_end]=xNew;
				rrg_data.states.push_back(xNew_state);
				for(i=0;i<DIM_STATE;i++)
				{
					rrg_data.gpu_states[rrg_data.vertices_end*DIM_STATE+i]=xNew_state[i];
				}
				rrg_data.vertices_end=rrg_data.vertices_end+1;
				// add new point to flann index
				flann::Matrix<float> newpoint(new float[DIM_STATE],1,DIM_STATE);
				for(int i=0;i<DIM_STATE;i++)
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
					if(equalVector(xNew_state,mpp_data.xInit_state))
					{
						rrg_data.xInit_id=xNew_id;
					}
				}

				dist = Norm(subVector(xNew_state,mpp_data.xInit_state,DIM_STATE));

				if ((dist<0.5)&& (xNew.c2g_value<rrg_data.xInit_c2gvalue))
				{
					rrg_data.xInit_c2gvalue=xNew.c2g_value;
					rrg_data.xInit_list.push_back(xNew_id);
				}

				for(int k=0;k<xNew.gpu_outgoing_edges_size;k++)
				{
					xHead_id=xNew.gpu_outgoing_edges[k];
					if(rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges_size<MAX_EDGES)
					{
						rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges[rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges_size]=xNew_id;
						rrg_data.gpu_vertices[xHead_id].gpu_outgoing_edges_size++;
					}
				}

				f_value = rrg_data.gpu_vertices[xNew.parent_id].h_value+rrg_data.gpu_vertices[xNew.parent_id].c2g_value;

				if(rrg_data.xInit_id==0)
				{
					c2g_init=INF;
				}
				else
				{
					c2g_init=rrg_data.gpu_vertices[rrg_data.xInit_id].c2g_value;
				}
				cout<<"c2ginit:"<<c2g_init<<endl;
				/*promising verteices included for PI procedures*/
				if(f_value<c2g_init)
				{
					rrg_data.B.push_back(xNew_id);
				}

				/*ball radius calculations*/
				n=rrg_data.vertices_end;
				new_ball_radius=pow((gamma*log(n)/(n*vball)),(1/d));
				if(new_ball_radius<Algorithm:: ball_radius)
				{
					Algorithm:: ball_radius=new_ball_radius;
				}
			}

			t2=clock();
			process_time=float(t2)-float(t3);
			cout<<"extend time:"<<process_time<<endl;

			if(iter%batch_size==0)
			{
				replan_flag=true; // call the replan module
				cout<<"******************* sart replanning *********************\n";
			}

			if((rrg_data.B.size()>B_size)&& replan_flag)
			{

				cout<<"start replanning"<<endl;
				while(true)
				{
					//----- Initialize vars for cuda kernel -------
					Vertex *device_vertices;
					int *device_Blist;
					float *device_states;
					float *device_delta_J;
					float *host_delta_J = new float[rrg_data.B.size()];
					Blist_size=rrg_data.B.size();
					//std::cout << "Bsize:" <<rrg_data.B.size()<< '\n';

					cout<<endl;
					const int BLIST_BYTES=rrg_data.B.size()*sizeof(int);
					const int DELTAJ_BYTES=rrg_data.B.size()*sizeof(float);
					const int STATES_BYTES=rrg_data.vertices_end*DIM_STATE*sizeof(float);
					const int VERTICES_BYTES=rrg_data.vertices_end*sizeof(struct Vertex);
					cudaMalloc((void**) &device_vertices, VERTICES_BYTES);
				  cudaMalloc((void**) &device_Blist, BLIST_BYTES);
					cudaMalloc((void**) &device_delta_J, DELTAJ_BYTES);
					cudaMalloc((void**) &device_states, STATES_BYTES);

					cudaMemcpy(device_vertices, rrg_data.gpu_vertices, VERTICES_BYTES, cudaMemcpyHostToDevice);
				  cudaMemcpy(device_Blist, &rrg_data.B[0], BLIST_BYTES, cudaMemcpyHostToDevice);
					cudaMemcpy(device_states, rrg_data.gpu_states, STATES_BYTES, cudaMemcpyHostToDevice);

					if(Blist_size<1024)
					{
						nthreads=Blist_size;
						nblocks=1;
					}
					else
					{
						nblocks=(Blist_size+1023)/1024;
						nthreads=1024;
					}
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
					cudaFree(device_vertices);
					cudaFree(device_states);
					cudaFree(device_delta_J);

					thrust::sort(host_delta_J,host_delta_J+rrg_data.B.size());

					if(Blist_size>MAX_ITER)
					{
						std::cout << "some error abort" << '\n';
						break;
					}

					cout<<"gpu delta_J:"<<host_delta_J[rrg_data.B.size()-1]<<endl;
					delta_J = host_delta_J[rrg_data.B.size()-1];

					t3=clock();
					process_time=float(t3)-float(t2);
					cout<<"replan time:"<<process_time<<endl;
					//cout<<"delta_J:"<<delta_J<<endl;
					if(delta_J<=epsilon)
					{
						break;
					}
					else
					{
						cout<<"Policy evaluation start"<<endl;

						// find cost to come value to initial vertex
						if(rrg_data.xInit_id==0)
						{
							J_init=INF;
						}
						else
						{
							xState_id=rrg_data.xInit_id;
							while(xState_id!=0)
							{
								q.push_back(xState_id);
								xState_id=rrg_data.gpu_vertices[xState_id].parent_id;
							}
							//cout<<"q list:";
							//printVectorInt(q);
							rrg_data.goal_path=q;
							rrg_data.gpu_vertices[0].c2g_value=0.;

							while(q.size()>0)
							{
								xState_id=q.back();
								q.pop_back();
								xState_parent_id=rrg_data.gpu_vertices[xState_id].parent_id;
								rrg_data.gpu_vertices[xState_id].c2g_value = rrg_data.gpu_vertices[xState_parent_id].c2g_value + computeCost(rrg_data.states.at(xState_id),rrg_data.states.at(xState_parent_id),DIM_STATE);
							}
							J_init=rrg_data.gpu_vertices[rrg_data.xInit_id].c2g_value;
						}

						B_list={0};
						q1.push_back(0);
						rrg_data.gpu_vertices[0].c2g_value=0;

						float *device_states;
						const int STATES_BYTES=rrg_data.vertices_end*DIM_STATE*sizeof(float);
						cudaMalloc((void**) &device_states, STATES_BYTES);

						Vertex *device_vertices;
						const int VERTICES_BYTES=rrg_data.vertices_end*sizeof(struct Vertex);
						cudaMalloc((void**) &device_vertices, VERTICES_BYTES);

						cudaMemcpy(device_vertices, rrg_data.gpu_vertices, VERTICES_BYTES, cudaMemcpyHostToDevice);
						cudaMemcpy(device_states, rrg_data.gpu_states, STATES_BYTES, cudaMemcpyHostToDevice);

						// starting from the goal vertex, with c2g_value =0, propogate the edge cost outward
						// to the children, prune the B list to promising vertices
						while(q1.size()>0)
						{
							xState_id=q1.front();
							q1.erase(q1.begin());
							//xState=rrg_data.states.at(xState_id);

							if(rrg_data.gpu_vertices[xState_id].h_value + rrg_data.gpu_vertices[xState_id].c2g_value < J_init)
							{
								nblocks=1;
								nthreads=rrg_data.gpu_vertices[xState_id].gpu_children_size;

								cudaPolicyEvaluate<<<nblocks,nthreads>>>(device_vertices,device_states, xState_id);

								for(i=0;i<rrg_data.gpu_vertices[xState_id].gpu_children_size;i++)
								{
									//cout<<"state and child:"<<xState_id<<","<<rrg_data.gpu_vertices[xState_id].gpu_children[i]<<endl;
									q1.push_back(rrg_data.gpu_vertices[xState_id].gpu_children[i]);
									B_list.push_back(rrg_data.gpu_vertices[xState_id].gpu_children[i]);
								}
							}
						}
						cudaMemcpy(rrg_data.gpu_vertices, device_vertices, VERTICES_BYTES, cudaMemcpyDeviceToHost);
						cudaFree(device_states);
						cudaFree(device_vertices);
						rrg_data.B = B_list;
						t2=clock();
						process_time=float(t2)-float(t3);
						cout<<"policy eval time:"<<process_time<<endl;
					}
				}
			}
			replan_flag=false;
			t2=clock();
			process_time=float(t2)-float(t1);
			cout<<"iteration time:"<<process_time<<endl;
		}
		return(rrg_data);
	}
};

int main()
{
	clock_t t1,t2;
	t1=clock();

	Algorithm alg;
	alg.num_step=10;
	alg.steer_length=1;
	alg.ball_radius=1.7*alg.steer_length;
	alg.gamma=1000;

	MPP mpp_data;
	mpp_data.dim_state=DIM_STATE;
	mpp_data.xInit_state={0,0};
	mpp_data.xGoal_state={0,8};
	mpp_data.operating_region.center={0,0};
	mpp_data.operating_region.size={20,20};
	mpp_data.obstacles=loadObstacles();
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

	//obstacle limits
	mpp_data.gpu_v_min_ob=new float[DIM_STATE*mpp_data.num_obstacles];
	mpp_data.gpu_v_max_ob=new float[DIM_STATE*mpp_data.num_obstacles];
	int j=0;
	for(int k=0;k<mpp_data.num_obstacles;k++)
	{
		for(int i=0;i<DIM_STATE;i++)
		{
			v_min=mpp_data.obstacles[k].center.at(i)-mpp_data.obstacles[k].size.at(i)/2.;
			v_max=mpp_data.obstacles[k].center.at(i)+mpp_data.obstacles[k].size.at(i)/2.;

			mpp_data.gpu_v_min_ob[j]=v_min;
			mpp_data.gpu_v_max_ob[j]=v_max;
			j++;
		}
	}

	cout <<"no. of obstacles:"<< mpp_data.obstacles.size()<<endl;

	RRG rrg_data;
	rrg_data.xInit_id=0;
	rrg_data.vertices_end=0;
	rrg_data.init_bias=0.1;
	rrg_data.local_bias=0.1;
	rrg_data.xInit_c2gvalue=INF;

	alg.printParams(rrg_data);

	rrg_data=alg.PIRRTsharp(mpp_data,rrg_data,MAX_ITER);

	t2=clock();
	float process_time=float(t2)-float(t1);
	cout<<"time:"<<process_time<<endl;
	cout<<"no of vertices:"<<rrg_data.states.size()<<endl;
	cout<<"xInit_id:"<<rrg_data.xInit_id<<endl;
	vec_states path = getPath(rrg_data);

	writeSolution(path,rrg_data);

	return 0;


}
