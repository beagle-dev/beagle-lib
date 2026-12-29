#include "libhmsbeagle/beagle.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#define CALL(x) do { int rc=(x); if(rc){printf("API %s %d\n",#x,rc);return 2;} } while(0)
int run(int s, int first, int single, int c){
    const int n=97,root=2,z=0,none=-1;
    const int e=single?-19:-141;
    long long flags=BEAGLE_FLAG_PROCESSOR_CPU|(getenv("M32O_SSE")?BEAGLE_FLAG_VECTOR_SSE:BEAGLE_FLAG_VECTOR_NONE)|BEAGLE_FLAG_THREADING_NONE|
       BEAGLE_FLAG_SCALING_AUTO|(single?BEAGLE_FLAG_PRECISION_SINGLE:BEAGLE_FLAG_PRECISION_DOUBLE);
    BeagleInstanceDetails info{};
    int b=beagleCreateInstance(2,3,0,s,n,1,1,c,1,nullptr,0,0,flags,&info);
    if(b<0||(info.flags&flags)!=flags)return 2;
    std::vector<int> parts(n),power(n,e);
    for(int i=0;i<n;i++)parts[i]=i<33?0:1;
    CALL(beagleSetPatternPartitions(b,2,parts.data()));
    std::vector<double> a(n*s),m(s*s*c),pi(s,1./s),cw(c,1./c),w(n,1.),sites(n),before(n*s*c),after(n*s*c);
    double mix=0;
    for(int l=0;l<c;l++){
        double factor=std::ldexp(1.,-l);
        for(int j=0;j<s;j++)m[(l*s+j)*s+j]=factor;
        mix+=factor*factor/c;
    }
    CALL(beagleSetStateFrequencies(b,z,pi.data()));
    CALL(beagleSetCategoryWeights(b,z,cw.data()));
    CALL(beagleSetPatternWeights(b,w.data()));
    CALL(beagleSetTransitionMatrix(b,z,m.data(),1));
    int bad=0,changed=0; double worst=0;
    // Prime both partitions with nonzero exponents. Clear each in turn, then
    // reactivate them in reverse order before clearing the first once again.
    int order[]={-1,first,1-first,1-first,first,first};
    for(int step=0;step<6;step++){
        int active=order[step];
        int exp=step==0||step==3||step==4?e:-1;
        std::fill(a.begin(),a.end(),std::ldexp(1.,exp));
        for(int j=0;j<2;j++)CALL(beagleSetTipPartials(b,j,a.data()));
        if(step==0){
            BeagleOperation op={root,none,none,0,z,1,z};
            CALL(beagleUpdatePartials(b,&op,1,none));
        }else{
            BeagleOperationByPartition op={root,none,none,0,z,1,z,active,none};
            CALL(beagleUpdatePartialsByPartition(b,&op,1));
        }
        CALL(beagleGetPartials(b,root,none,after.data()));
        for(int i=0;i<n;i++){
            if(step==0||parts[i]==active)power[i]=exp;
            else for(int l=0;l<c;l++)for(int j=0;j<s;j++){
                int k=(l*n+i)*s+j;
                changed+=before[k]!=after[k];
            }
        }
        before=after;
        CALL(beagleAccumulateScaleFactors(b,&root,1,none));
        double total=0;
        CALL(beagleCalculateRootLogLikelihoods(b,&root,&z,&z,&none,1,&total));
        CALL(beagleGetSiteLogLikelihoods(b,sites.data()));
        double sum=0,err=0;
        for(int i=0;i<n;i++){
            double target=2*power[i]*std::log(2.)+std::log(mix);
            sum+=target;
            err=std::isfinite(sites[i])?std::max(err,std::abs(sites[i]-target)):INFINITY;
        }
        err=std::isfinite(total)?std::max(err,std::abs(total-sum)/n):INFINITY;
        worst=std::max(worst,err);bad+=err>(single?2e-5:1e-10);
        printf("step=%d active=%d error=%.10g\n",step,active,err);
    }
    printf("bad_steps=%d changed=%d worst=%.10g\n",bad,changed,worst);
    CALL(beagleFinalizeInstance(b));
    return bad||changed;
}

int main(){
    int failures=0;
    for (int states : {4,20}) for (int first : {0,1})
        for (int precision : {0,1}) for (int categories : {1,2,4})
            failures += run(states,first,precision,categories)!=0;
    printf("AUTO partition cases failed=%d\n",failures);
    return failures?1:0;
}
