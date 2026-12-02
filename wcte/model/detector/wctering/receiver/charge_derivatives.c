/* Charged track light and its twelve derivatives. Each SIMD lane is a PMT. */
#include "charged_receiver.h"

extern Vec VEC_UNARY(exp)(Vec);

void charged_jacobian(size_t nr, size_t nn, const double *positions, const double *normals,
                      const double *x,const double *nodes,const double *weight,
                      const double *points,const double *axes,const double *dp,const double *du,
                      const double *emission,const double *cosines,const double *table,
                      size_t count,double low,double step,double *out,double *jac) {
    const Vec zero=fill(0.), one=fill(1.);
    const double v0=exp(2.*x[11]);
    for (size_t i=0;i<nr;i+=LANES) {
        const size_t lanes=nr-i<LANES ? nr-i : LANES;
        Vec pos[3],normal[3],grad[12],flux=zero;
        for (int k=0;k<3;k++) {
            pos[k]=read_column(positions,i,lanes,k);normal[k]=read_column(normals,i,lanes,k);
        }
        for(int k=0;k<12;k++) grad[k]=zero;
        for(size_t j=0;j<nn;j++) {
            const double *p=points+3*j, *a=axes+3*j, *e=emission+9*j;
            const Vec dx=pos[0]-p[0],dy=pos[1]-p[1],dz=pos[2]-p[2];
            const Vec d=maximum(square_root(dx*dx+dy*dy+dz*dz),fill(1.e-9));
            const Vec projection=dx*a[0]+dy*a[1]+dz*a[2];
            const double lo=cosines[2*j],hi=cosines[2*j+1];
            if(!any_lane((Vec)((projection>=d*(lo-4.e-14)) & (projection<=d*(hi+4.e-14))))) continue;
            const Vec inv=one/d;
            const Vec rx=dx*inv,ry=dy*inv,rz=dz*inv;
            const Vec co=rx*a[0]+ry*a[1]+rz*a[2];
            const Vec lit=(Vec)((co>=fill(lo)) & (co<=fill(hi)));
            if(!any_lane(lit)) continue;
            const Vec clipped=minimum(maximum(co,fill(-1.+1.e-10)),fill(1.-1.e-10));
            const Vec residual=choose(lit,v_acos(clipped)-e[0],zero);
            const Vec incident=normal[0]*rx+normal[1]*ry+normal[2]*rz;
            const Vec invden=one/(d*d+10000.);
            Vec acc,da;
#if LANES == 8
            vector_cap_and_slope(-incident,table,count,low,step,&acc,&da);
#else
            for(int lane=0;lane<LANES;lane++) {
                double val,der;
                cap_at(-incident[lane],table,count,low,step,&val,&der);
                acc[lane]=val;da[lane]=der;
            }
#endif
            const Vec raw=acc*invden, exposure=maximum(raw,fill(1.e-30));
            const Vec angular=VEC_UNARY(exp)(-.5*residual*residual/e[6]);
            const Vec w=choose(lit,fill(weight[j]),zero);
            const Vec unit=w*angular*e[1],v=exposure*unit;
            const Vec clean=(Vec)((co>fill(-1.+1.e-10)) & (co<fill(1.-1.e-10)));
            const Vec slope=choose(clean,residual/(e[6]*square_root(one-clipped*clipped)),zero);
            const Vec force=v*slope,invforce=force*inv;
            const Vec cap=choose((Vec)(raw>fill(1.e-30)),unit*da*inv*invden,zero);
            const Vec radial=choose((Vec)(raw>fill(1.e-30)),2.*v*invden,zero);
            const Vec gx=cap*(normal[0]-incident*rx)+radial*dx-invforce*(a[0]-clipped*rx);
            const Vec gy=cap*(normal[1]-incident*ry)+radial*dy-invforce*(a[1]-clipped*ry);
            const Vec gz=cap*(normal[2]-incident*rz)+radial*dz-invforce*(a[2]-clipped*rz);
            const Vec tx=force*rx,ty=force*ry,tz=force*rz;
            const double *jp=dp+36*j,*jt=du+36*j;
            // The position block of an arc is the identity in millimetres.
            grad[0]+=1000.*gx;grad[1]+=1000.*gy;grad[2]+=1000.*gz;
            for(int k=3;k<11;k++)
                grad[k]+=gx*jp[k]+gy*jp[12+k]+gz*jp[24+k]+tx*jt[k]+ty*jt[12+k]+tz*jt[24+k];
            const Vec energy=w*exposure*angular*e[2]*(one+e[3]*(residual/e[6]-e[4]));
            const Vec scatter=v*(residual*residual/(2.*e[6]*e[6])-e[5]);
            grad[9]+=1000.*(1.-x[10]*nodes[j])*energy+scatter*e[7];
            grad[10]+=-1000.*x[9]*nodes[j]*energy+scatter*e[8];
            grad[11]+=scatter*(2.*v0);
            flux+=v;
        }
        for(size_t lane=0;lane<lanes;lane++) {
            out[i+lane]=flux[lane];
            for(int k=0;k<12;k++) jac[12*(i+lane)+k]=grad[k][lane];
        }
    }
}
