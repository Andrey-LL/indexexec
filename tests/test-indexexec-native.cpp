#include "indexexec-native-core.h"
#include <random>
#include <iostream>
#include <vector>
#include <cstdlib>
using namespace ixnative;
#define CHECK(x) do { if(!(x)){std::cerr<<"FAIL line "<<__LINE__<<": "<<#x<<'\n';std::exit(1);} }while(0)
static uint8_t code(Format f,std::mt19937 &r){if(f==Format::structural)return r()%32;uint8_t v=0;for(int j=0;j<4;j++){int t=r()%3;if(t==1)v|=1<<j;if(t==2)v|=16<<j;}return v;}
static int reference_dot(Format f,uint8_t c,const int8_t *a,int q){int result=0,n=0;for(int j=0;j<4;j++){int w=0;if(f==Format::mask)w=((c>>j)&1)-((c>>(j+4))&1);else if(j!=((c&15)>>2)){w=(n==0||!(c&(1<<(2-n))))?1:-1;if(c&16)w=-w;n++;}int i=f==Format::mask?4*q+j:64*(q/16)+(q%16)+16*j;result+=w*a[i];}return result;}
static size_t test_stride(Format f){
#if defined(IX_ARM)
    if(f==Format::structural)return 4096;
#else
    (void)f;
#endif
    return 2048;
}
static int decode_table(Format f,uint8_t c,const uint8_t *base,int q,uint8_t flag){
    if(flag==3||flag==4){CHECK(f==Format::structural);const uint8_t *t=base+q*(flag==3?32:64);unsigned i=c&31;if(flag==3)return int(int8_t(t[i]));unsigned v=unsigned(t[i])|(unsigned(t[32+i])<<8);return v>=32768?int(v)-65536:int(v);}
    CHECK(flag==0||flag==1||flag==2||flag==5);
    return table_dot(f,c,base+q*(flag==2?16:32),flag);
}
int main(){std::mt19937 rng(12345);size_t cases=0;constexpr int B=3;std::vector<uint8_t>w(B*2048);int8_t a[B][256];float d[B];uint16_t s[B*32];uint8_t flags[B];float out[32],ref[32];
for(auto f:{Format::mask,Format::structural}){
const size_t stride=test_stride(f);std::vector<uint8_t> lut(B*stride+64,0xa5);
for(auto mode:{Mode::q8,Mode::l1,Mode::q7,Mode::q6,Mode::q5,Mode::q4})for(int rep=0;rep<1000;rep++){
  for(int b=0;b<B;b++){d[b]=(b&1?-1:1)*std::ldexp(float(3+b),-9);for(int i=0;i<256;i++){int v=int(rng()%256)-128;if(rep%11==0)v=-128;if(rep%13==0)v=127;if(rep%17==0)v=0;a[b][i]=v;}if(mode==Mode::l1){float x[256];for(int i=0;i<256;i++)x[i]=float(a[b][i])*0.03125f;CHECK(l1_quantize(f,x,a[b],d[b]));}else requantize(a[b],d[b],mode);flags[b]=build_block(f,a[b],lut.data()+b*stride,mode);
    for(int q=0;q<64;q++)for(int j=0;j<32;j++)w[b*2048+q*32+j]=code(f,rng);for(int j=0;j<32;j++)s[b*32+j]=uint16_t(0x3400+((j+b)%8)*0x100);
    for(int q=0;q<64;q++){for(int c=0;c<(f==Format::mask?256:32);++c){if(f==Format::mask&&((c&15)&(c>>4)))continue;CHECK(decode_table(f,uint8_t(c),lut.data()+b*stride,q,flags[b])==reference_dot(f,uint8_t(c),a[b],q));}}
  }
  CHECK(std::all_of(lut.begin()+B*stride,lut.end(),[](uint8_t x){return x==0xa5;}));
  std::fill(ref,ref+32,0.f);for(int b=0;b<B;b++)for(int j=0;j<32;j++){int sum=0;for(int q=0;q<64;q++)sum+=reference_dot(f,w[b*2048+q*32+j],a[b],q);ref[j]=std::fma(float(sum)*d[b],half(s[b*32+j]),ref[j]);}
  tile(f,w.data(),lut.data(),d,s,flags,out,B,mode,stride);CHECK(memcmp(out,ref,sizeof(out))==0);tile(f,w.data(),lut.data(),d,s,flags,out,B,mode,stride,true);CHECK(memcmp(out,ref,sizeof(out))==0);cases++;
}}
std::cout<<"PASS "<<cases<<" multi-block cases; all 6 modes, both formats, exact LUT integer and FP32 output parity; ISA="<<accelerated()<<"\n";
for(auto f:{Format::mask,Format::structural})for(auto m:{Mode::q6,Mode::q5,Mode::q4}){int8_t a0[256];int bound=(1<<(int(m)-1))-1;for(int i=0;i<256;i++)a0[i]=(i&1)?bound:-bound;std::vector<uint8_t> l(test_stride(f));CHECK(build_block(f,a0,l.data(),m)==2);int worst=(f==Format::mask?4:3)*bound*signed_width(m);CHECK(worst<=127);}
std::cout<<"PASS signed accumulation bounds\n";
}
