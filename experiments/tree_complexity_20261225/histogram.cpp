// Pair logistic loss. Each pair contributes opposite negative gradients.
// Scale so the sum of diagonal curvatures at score zero equals sum(recency).
#include <algorithm>
#include <vector>
#include <cmath>
extern "C" void derivatives(int mode,int days,const int *ends,const double*y,const double*w,const double*p,double*g,double*h){
 int n=ends[days]; std::vector<double> e(n);
 for(int i=0;i<n;i++){e[i]=std::exp(std::clamp(p[i],-300.,300.));g[i]=h[i]=0;}
 double total=0,mass=0;
 for(int d=0;d<days;d++){
  int a=ends[d],b=ends[d+1]; double m=0;
  for(int i=a;i<b;i++){
   double gi=0,hi=0;
   for(int j=a;j<i;j++){
    double diff=y[i]-y[j];
    double v=mode==1?double(diff!=0):std::abs(diff);
    double q=e[i]/(e[i]+e[j]);
    double u=v*(double(diff>0)-q),r=v*q*(1-q);
    gi+=u; hi+=r; g[j]-=u; h[j]+=r; m+=v;
   }
   g[i]+=gi;h[i]+=hi;
  }
  if(m==0) continue;
  total+=w[a]*(b-a);mass+=m*w[a];
  double scale=mode==2?w[a]:2*w[a]*(b-a)/m;
  for(int i=a;i<b;i++){g[i]*=scale;h[i]*=scale;}
 }
 if(mode==2 && mass>0)for(int i=0;i<n;i++){g[i]*=2*total/mass;h[i]*=2*total/mass;}
}
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
struct Bin {
    double gradient = 0, weight = 0;
    int count = 0;
    void add(const Bin &b) { gradient += b.gradient; weight += b.weight; count += b.count; }
};
struct Split {
    int feature = -1, threshold = 0;
    bool missing_left = false;
    double gain = 0;
};
double score(double g, double h) { return g*g/(h+10.0); }
bool left(const Split &s, unsigned char b) {
    return b == 63 ? s.missing_left : b <= s.threshold;
}
}

extern "C" void forecast_tree(int mode,int days,const int *ends,int n, int p, int m, const unsigned char *bins,
        const unsigned char *test, const double *y, const double *weights, double *out,int depth_limit,int max_leaves,int min_leaf,int rounds,int *log) {
    double total=0, weight=0;
    for (int i=0;i<n;++i) { total += y[i]*weights[i]; weight += weights[i]; }
    if(mode)total=0; std::vector<double> curvature(weights,weights+n); std::vector<double> pred(n,total/weight), gradient(n);
    std::fill(out,out+m,total/weight);
    for (int iter=0;iter<rounds;++iter) {
        std::vector<int> node(n,1), test_node(m,1);
        if(mode) derivatives(mode,days,ends,y,weights,pred.data(),gradient.data(),curvature.data()); else for (int i=0;i<n;++i) gradient[i]=static_cast<float>((y[i]-pred[i])*weights[i]);
        std::array<Split,32> best{};
        // Grow all eligible nodes, then choose reachable splits by largest gain.
        for (int depth=0;depth<depth_limit;++depth) {
            int first=1<<depth, last=2*first;
            
            for (int f=0;f<p;++f) {
                std::array<std::array<Bin,64>,16> hist{};
                const auto *col=bins+f*n;
                for (int i=0;i<n;++i) {
                    auto &b=hist[node[i]][col[i]];
                    b.gradient+=gradient[i]; b.weight+=curvature[i]; ++b.count;
                }
                bool has_missing=false;
                for (int j=1;j<last;++j) has_missing |= hist[j][63].count>0;
                for (int j=first;j<last;++j) {
                    Bin all{};
                    for (const auto &b:hist[j]) all.add(b);
                    if (all.count<2*min_leaf) continue;
                    for (int missing=0;missing<=int(has_missing);++missing) {
                        Bin a=missing ? hist[j][63] : Bin{};
                        for (int k=0;k<63;++k) {
                            a.add(hist[j][k]);
                            if (a.count<min_leaf || all.count-a.count<min_leaf) continue;
                            double gain=score(a.gradient,a.weight)
                                +score(all.gradient-a.gradient,all.weight-a.weight)
                                -score(all.gradient,all.weight);
                            if (gain>best[j].gain)
                                best[j]={f,k,has_missing ? bool(missing) : a.count>all.count-a.count,gain};
                        }
                    }
                }
            }
            auto route=[&](auto &nodes,const auto *x,int size) {
                for (int i=0;i<size;++i) {
                    int j=nodes[i];
                    if (j<first || best[j].feature<0) continue;
                    const auto &s=best[j];
                    nodes[i]=2*j+!left(s,x[s.feature*size+i]);
                }
            };
            route(node,bins,n); route(test_node,test,m);
        }
        bool active[32]={}, split[32]={};
        active[1]=true;
        int *info=log+iter*64;
        for(int k=1;k<max_leaves;k++){
            int t=0;
            for(int j=1;j<(1<<depth_limit);j++)
                if(active[j] && best[j].gain>best[t].gain)t=j;
            if(!t)break;
            active[t]=false;split[t]=true;
            active[2*t]=active[2*t+1]=true;
            info[t]=best[t].feature+1;
        }
        if(max_leaves<(1<<depth_limit)){
            for(auto &j:node)while(!active[j]) j/=2;
            for(auto &j:test_node)while(!active[j]) j/=2;
        }
        std::array<Bin,32> leaves{};
        for (int i=0;i<n;++i) { leaves[node[i]].count++;leaves[node[i]].gradient+=gradient[i]; leaves[node[i]].weight+=curvature[i]; }
        for(int j=1;j<32;j++) if(active[j]){
            int count=leaves[j].count;
            info[32+j]=count;
            info[j]= j>=(1<<depth_limit)?-1:best[j].feature>=0?-2:count<2*min_leaf?-3:-4;
        }
        std::array<double,32> update{};
        for (int j=1;j<32;++j) update[j]=0.1*leaves[j].gradient/(leaves[j].weight+10.0);
        for (int i=0;i<n;++i) pred[i]+=update[node[i]];
        for (int i=0;i<m;++i) out[i]+=update[test_node[i]];
        if(iter+1<rounds){std::copy(out,out+m,out+m);out+=m;}
    }
}
