// Weighted ridge sufficient statistics using the frozen v3 preprocessing rules.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" void stats(const double* rows,int n,int d,double* out){
  const int stride=d+2;
  std::vector<double> cols((d+1)*n,1.),weighted(n),values;
  double total=0; for(int i=0;i<n;i++) total+=rows[i*stride+d+1];
  for(int j=0;j<d;j++){
    values.clear();
    for(int i=0;i<n;i++) if(std::isfinite(rows[i*stride+j]))values.push_back(rows[i*stride+j]);
    double med=0;
    if(!values.empty()){auto mid=values.begin()+values.size()/2;std::nth_element(values.begin(),mid,values.end());med=*mid;}
    double *x=&cols[(j+1)*n], avg=0,var=0;
    for(int i=0;i<n;i++){double v=rows[i*stride+j];x[i]=std::isfinite(v)?v:med;avg+=x[i];} avg/=n;
    for(int i=0;i<n;i++){x[i]-=avg;var+=x[i]*x[i];} double sd=std::sqrt(var/n);if(!sd)sd=1;
    for(int i=0;i<n;i++)x[i]=std::clamp(x[i]/sd,-5.,5.);
    out[j]=med;out[d+j]=avg;out[2*d+j]=sd;
  }
  double* gram=out+3*d;double* rhs=gram+(d+1)*(d+1);
  for(int j=0;j<=d;j++){
    double b=0;
    for(int i=0;i<n;i++){weighted[i]=cols[j*n+i]*rows[i*stride+d+1];b+=weighted[i]*std::clamp(rows[i*stride+d],-.15,.15);}rhs[j]=b/total;
    for(int k=j;k<=d;k++){double s=0;const double* x=&cols[k*n];
      #pragma omp simd reduction(+:s)
      for(int i=0;i<n;i++)s+=weighted[i]*x[i];
      gram[j*(d+1)+k]=gram[k*(d+1)+j]=s/total;
    }
  }
}
