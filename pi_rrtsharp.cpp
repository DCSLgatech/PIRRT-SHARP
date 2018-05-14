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

using namespace std;
using namespace flann;


#define INF 99999999.00 	//define a 'large' number
#define DIM_STATE 2 		//dimensions of problem
#define MAX_ITER 2500 		// run the problem for # of iterations
#define MAX_EDGES 500 		//limit max connections for a vertex
#define MAX_CHILDREN 500 	//limit max children for a vertex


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

};

// Vertex storing information a node in the graph
struct Vertex
{
	int id;
	float c2g_value;
	float h_value;
	int parent_id;
	int old_parent_id;
	int gpu_outgoing_edges[MAX_EDGES];
	float gpu_edge_cost[MAX_EDGES];
	int gpu_outgoing_edges_size;
};

// Graph structure, stored as a array of Vertices
struct RRG
{
	struct Vertex *gpu_vertices;
	//std::vector<vec_float> states;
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
	float xState[DIM_STATE];

	while(xState_id!=0)
	{
		for(int i=0;i<DIM_STATE;i++)
		{
			xState[i]=rrg_data.gpu_states[xState_id*DIM_STATE+i];
		}
		vec_float vec_xState(xState,xState+DIM_STATE);
		path.push_back(vec_xState);
		xState_id=rrg_data.gpu_vertices[xState_id].parent_id;
	}
	for(int i=0;i<DIM_STATE;i++)
	{
		xState[i]=rrg_data.gpu_states[0*DIM_STATE+i];
	}
	vec_float vec_xState(xState,xState+DIM_STATE);
	path.push_back(vec_xState);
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
	float xState[DIM_STATE];
	float xParent[DIM_STATE];
	for(int k=0;k<rrg_data.vertices_end;k++)
	{
		for(int i=0;i<DIM_STATE;i++)
		{
			xState[i]=rrg_data.gpu_states[k*DIM_STATE+i];
		}
		vec_float vec_xState(xState,xState+DIM_STATE);
		//vec_float xState=rrg_data.states.at(k);
		int xParent_id=rrg_data.gpu_vertices[k].parent_id;
		for(int i=0;i<DIM_STATE;i++)
		{
			xParent[i]=rrg_data.gpu_states[xParent_id*DIM_STATE+i];
		}
		vec_float vec_xParent(xParent,xParent+DIM_STATE);
		//vec_float xParent=rrg_data.states.at(xParent_id);
		myfile<<xState[0]<<","<<xState[1]<<","<<xParent[0]<<","<<xParent[1]<<endl;
	}
	myfile.close();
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
	//-----------------------------------Initialize RRG----------------------------------------
	Vertex xGoal;
	xGoal.parent_id=0;
	xGoal.gpu_outgoing_edges_size=0;
	xGoal.c2g_value=0;
	xGoal.h_value=computeCost(mpp_data.xGoal_state,mpp_data.xInit_state,DIM_STATE);
	xGoal.id=rrg_data.vertices_end;
	rrg_data.gpu_vertices[rrg_data.vertices_end]=xGoal;
	for(int i=0;i<DIM_STATE;i++)
	{
		rrg_data.gpu_states[i]=mpp_data.xGoal_state[i];
	}
	rrg_data.vertices_end=rrg_data.vertices_end+1;

	//----------- declare relevant vars --------------
	int Blist_size,xCurr_id;
	float xRandom_state[DIM_STATE];
	float edir[DIM_STATE];
	int B_size=0;
	int xNearest_id,local_state_random,local_state_id,no_neighbors,xNear_id,xNew_id,xHead_id,xNeigh_id;
	int n,xState_id,i,nthreads,nblocks,k;
	vec_float local_state,xState;
	float urand,x_min,x_max,dist,temp_cost,f_value,c2g_init,vball,d,new_ball_radius,kmul,edge_cost;
	bool collision_check,inclusion_check;
	Vertex xNew;

	float delta_J,J_init,temp,J,J_old;
	int xState_parent_id,xState_children_id;
	float xCurr_state[DIM_STATE],xNeigh_state[DIM_STATE];
	vec_int old_parent_children,q,Near_list,B_list,q1,closed_list;
	float x_curr[DIM_STATE];
	float xNew_state[DIM_STATE],xNearest_state[DIM_STATE],xNear_state[DIM_STATE];

	
	//-------------------- FLANN variables --------------------------------------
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
	int *device_Blist,*xSucc_list;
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
	int batch_size=1;

	//--------------------------- RRT parameters -----------------------------
	float steer_length=1.;					// range or step size
	float ball_radius=1.7*steer_length;		// radius for rewiring
	float gamma=1000;						
	float obs_resolution=0.1;				// for obs checking 
	float epsilon=0.000;					// DP convergence param

	
	//----------------------- Main Loop ----------------------------------------
	// Execute RRT# for MAX_ITER number of iterations 

	for(int iter=0; iter<=max_iter; iter++)
	{
		cout <<"*********iteration*********:"<<iter<<endl;

		B_size=rrg_data.B.size();
		
		// ----------------------- random point generation ---------------------- //
		
		// Goal Bias with small probab
		if ((urand<rrg_data.init_bias))
		{
			for(i=0;i<DIM_STATE;i++)
			{
				urand = uni_dis(gen);
				xRandom_state[i]=mpp_data.xInit_state[i]+2*urand;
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
		// -----------------------------------------------------------------------------//

		//------------------------------- Extend Module --------------------------------//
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

  		no_neighbors=flann_ind->radiusSearch(query, indices, dists, ball_radius*ball_radius, flann::SearchParams(16));

  		if(no_neighbors==0)
  		{
  			no_neighbors=flann_ind->knnSearch(query, indices, dists, std::min(rrg_data.vertices_end,2), flann::SearchParams(16));
		}
		//cout<<"no neighbors"<<no_neighbors<<endl;
  		float *np=flann_ind->getPoint(indices[0][0]);
  		//std::cout << "xnearest flann "<<indices[0][0]<<":"<<*np<<","<<*(np+1)<<endl;
		xNearest_id=indices[0][0];
		for(i=0;i<DIM_STATE;i++)
		{
			xNearest_state[i]=rrg_data.gpu_states[xNearest_id*DIM_STATE+i];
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
			
			xNew.id=rrg_data.vertices_end;
			xNew.gpu_outgoing_edges_size=0;
			xNew.h_value=0;
			edge_cost=0;
			for(i=0;i<DIM_STATE;i++)
			{
				xNew.h_value = xNew.h_value + (xNew_state[i]-mpp_data.xInit_state[i])*(xNew_state[i]-mpp_data.xInit_state[i]);
				edge_cost = edge_cost + (xNew_state[i]-xNearest_state[i])*(xNew_state[i]-xNearest_state[i]);
			}
			xNew.h_value=pow(xNew.h_value,0.5);
			edge_cost=pow(edge_cost,0.5);
			xNew.c2g_value=edge_cost+rrg_data.gpu_vertices[xNearest_id].c2g_value;
			xNew.parent_id=xNearest_id;

			if(rrg_data.gpu_vertices[xNearest_id].gpu_outgoing_edges_size<MAX_EDGES)
			{
				xNew.gpu_outgoing_edges[xNew.gpu_outgoing_edges_size]=xNearest_id;
				xNew.gpu_edge_cost[xNew.gpu_outgoing_edges_size]=edge_cost;
				xNew.gpu_outgoing_edges_size++;

				rrg_data.gpu_vertices[xNearest_id].gpu_outgoing_edges[rrg_data.gpu_vertices[xNearest_id].gpu_outgoing_edges_size]=xNew.id;
				rrg_data.gpu_vertices[xNearest_id].gpu_edge_cost[rrg_data.gpu_vertices[xNearest_id].gpu_outgoing_edges_size]=edge_cost;
				rrg_data.gpu_vertices[xNearest_id].gpu_outgoing_edges_size++;
			}

			//--------------- neighbor check ---------------------
			for (k=1;k<no_neighbors;k++)
			{
				//cout<<"k:"<<k<<"no_neighbors:"<<no_neighbors<<endl;
				xNear_id=indices[0][k];
				for(i=0;i<DIM_STATE;i++)
				{
					xNear_state[i]=rrg_data.gpu_states[xNear_id*DIM_STATE+i];
				}
				//xNear_state=rrg_data.states.at(xNear_id);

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
					edge_cost=0;
					for(i=0;i<DIM_STATE;i++)
					{
						edge_cost=edge_cost+(xNew_state[i]-xNear_state[i])*(xNew_state[i]-xNear_state[i]);
					}
					edge_cost=pow(edge_cost,0.5);
					temp_cost=edge_cost+rrg_data.gpu_vertices[xNear_id].c2g_value;

					if(xNew.c2g_value>temp_cost)
					{
						xNew.c2g_value=temp_cost;
						xNew.parent_id=xNear_id;
						xNew.old_parent_id=xNear_id;
					}
					//xNew.outgoing_edges.push_back(xNear_id);
					if((xNew.gpu_outgoing_edges_size<MAX_EDGES)&&(rrg_data.gpu_vertices[xNear_id].gpu_outgoing_edges_size<MAX_EDGES))
					{
						xNew.gpu_outgoing_edges[xNew.gpu_outgoing_edges_size]=xNear_id;
						xNew.gpu_edge_cost[xNew.gpu_outgoing_edges_size]=edge_cost;
						xNew.gpu_outgoing_edges_size++;

						rrg_data.gpu_vertices[xNear_id].gpu_outgoing_edges[rrg_data.gpu_vertices[xNear_id].gpu_outgoing_edges_size]=xNew.id;
						rrg_data.gpu_vertices[xNear_id].gpu_edge_cost[rrg_data.gpu_vertices[xNear_id].gpu_outgoing_edges_size]=edge_cost;
						rrg_data.gpu_vertices[xNear_id].gpu_outgoing_edges_size++;
					}
				}
			}

			if(xNew.gpu_outgoing_edges_size>0)
			{
				
				rrg_data.gpu_vertices[rrg_data.vertices_end]=xNew;
				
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
						cout<<"************************ first solution found ******************:"<<iter<<endl;
						rrg_data.xInit_id=xNew.id;
					}
				}

				if ((xNew.h_value<0.5)&& (xNew.c2g_value<rrg_data.xInit_c2gvalue))
				{
					rrg_data.xInit_c2gvalue=xNew.c2g_value;
					rrg_data.xInit_list.push_back(xNew.id);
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
				
				// --- promising verteices included for PI procedures ---
				if(f_value<c2g_init)
				{
					rrg_data.B.push_back(xNew.id);
				}				
			}
		}

		/*ball radius calculations*/
		n=rrg_data.vertices_end;
		new_ball_radius=std::min(steer_length,(float)pow((gamma*log(n)/(n*vball)),(1/d)));
		if(new_ball_radius<ball_radius)
		{
			ball_radius=new_ball_radius;
		}

		if(iter%batch_size==0)
		{
			replan_flag=true; // call the replan module
		}
		//replan_flag=false;
		if((rrg_data.B.size()>B_size)&& replan_flag)
		{
			cout<<"start replanning"<<endl;
						
			while(true)
			{
				delta_J=-INF;

				for(int curr_vert=0;curr_vert<rrg_data.B.size();curr_vert++)
				{
					xCurr_id=rrg_data.B[curr_vert];
					xSucc_list=rrg_data.gpu_vertices[xCurr_id].gpu_outgoing_edges;
					J=rrg_data.gpu_vertices[xCurr_id].c2g_value;

					for(k=0;k<DIM_STATE;k++)
					{
						xCurr_state[k]=rrg_data.gpu_states[xCurr_id*DIM_STATE+k];
					}
					// cout<<"chosing vert"<<endl;
					for(i=0;i<rrg_data.gpu_vertices[xCurr_id].gpu_outgoing_edges_size;i++)
					{
						xNeigh_id=xSucc_list[i];
						for(k=0;k<DIM_STATE;k++)
						{
							xNeigh_state[k]=rrg_data.gpu_states[xNeigh_id*DIM_STATE+k];
						}
						edge_cost=0;
						for(k=0;k<DIM_STATE;k++)
						{
							edge_cost=edge_cost+(xNeigh_state[k]-xCurr_state[k])*(xNeigh_state[k]-xCurr_state[k]);
						}
						edge_cost=pow(edge_cost,0.5);
						temp_cost=edge_cost+rrg_data.gpu_vertices[xNeigh_id].c2g_value;
						if(J>temp_cost)
						{
							J=temp_cost;
							// xCurr_parent_id=xNeigh_id;
							rrg_data.gpu_vertices[xCurr_id].parent_id=xNeigh_id;
						}
					}
					if(abs(rrg_data.gpu_vertices[xCurr_id].c2g_value-J)>delta_J)
					{
						delta_J=abs(rrg_data.gpu_vertices[xCurr_id].c2g_value-J);
					}
				}				
				

				if(Blist_size>MAX_ITER)
				{
					std::cout << "some error abort" << '\n';
					break;
				}

				cout<<"delta_J:"<<delta_J<<endl;

				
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
						q1={xState_id};
						while(xState_id!=0)
						{
							xState_parent_id=rrg_data.gpu_vertices[xState_id].parent_id;
							q1.push_back(xState_parent_id);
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
					rrg_data.goal_path=q1;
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
						xSucc_list=rrg_data.gpu_vertices[xState_id].gpu_outgoing_edges;
						inclusion_check=rrg_data.gpu_vertices[xState_id].h_value + rrg_data.gpu_vertices[xState_id].c2g_value < J_init;

						for(i=0;i<rrg_data.gpu_vertices[xState_id].gpu_outgoing_edges_size;i++)
						{
							//cout<<"xState_id:"<<xState_id<<"xNeigh_id:"<<rrg_data.gpu_vertices[xState_id].gpu_outgoing_edges[i]<<endl;
							xNeigh_id=xSucc_list[i];
							if(rrg_data.gpu_vertices[xNeigh_id].parent_id==xState_id)
							{
								rrg_data.gpu_vertices[xNeigh_id].c2g_value=rrg_data.gpu_vertices[xState_id].gpu_edge_cost[i]+rrg_data.gpu_vertices[xState_id].c2g_value;

								if(inclusion_check)
								{
									q1.push_back(xNeigh_id);
									//cout<<"q1 push_back:"<<xState_children_id<<endl;
									B_list.push_back(xNeigh_id);
								}
							}
						}
					}
					rrg_data.B = B_list;
				}
			}
		}
		replan_flag=false;			
	}

	
	

	return(rrg_data);
	
}


int main()
{
	clock_t t1,t2;
	t1=clock();

	MPP mpp_data;
	mpp_data.dim_state=DIM_STATE;
	mpp_data.xInit_state={0,0};
	mpp_data.xGoal_state={0,8};
	mpp_data.operating_region.center={0,0};
	mpp_data.operating_region.size={20,20};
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
	//cout<<"no of vertices:"<<rrg_data.states.size()<<endl;
	cout<<"xInit_id:"<<rrg_data.xInit_id<<endl;
	vec_states path = getPath(rrg_data);

	writeSolution(path,rrg_data);

	return 0;

}
