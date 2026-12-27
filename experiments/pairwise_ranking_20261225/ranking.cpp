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
        const unsigned char *test, const double *y, const double *weights, double *out) {
    double total=0, weight=0;
    for (int i=0;i<n;++i) { total += y[i]*weights[i]; weight += weights[i]; }
    if(mode)total=0; std::vector<double> curvature(weights,weights+n); std::vector<double> pred(n,total/weight), gradient(n);
    std::fill(out,out+m,total/weight);
    for (int iter=0;iter<35;++iter) {
        std::vector<int> node(n,1), test_node(m,1);
        if(mode) derivatives(mode,days,ends,y,weights,pred.data(),gradient.data(),curvature.data()); else for (int i=0;i<n;++i) gradient[i]=static_cast<float>((y[i]-pred[i])*weights[i]);
        for (int depth=0;depth<2;++depth) {
            int first=1<<depth, last=2*first;
            std::array<Split,4> best{};
            for (int f=0;f<p;++f) {
                std::array<std::array<Bin,64>,4> hist{};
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
                    if (all.count<1000) continue;
                    for (int missing=0;missing<=int(has_missing);++missing) {
                        Bin a=missing ? hist[j][63] : Bin{};
                        for (int k=0;k<63;++k) {
                            a.add(hist[j][k]);
                            if (a.count<500 || all.count-a.count<500) continue;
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
        std::array<Bin,8> leaves{};
        for (int i=0;i<n;++i) { leaves[node[i]].gradient+=gradient[i]; leaves[node[i]].weight+=curvature[i]; }
        std::array<double,8> update{};
        for (int j=1;j<8;++j) update[j]=0.1*leaves[j].gradient/(leaves[j].weight+10.0);
        for (int i=0;i<n;++i) pred[i]+=update[node[i]];
        for (int i=0;i<m;++i) out[i]+=update[test_node[i]];
    }
}
