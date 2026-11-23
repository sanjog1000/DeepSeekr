#pragma once
#include <cstddef>
namespace mse {
// Conservative globally routable unicast policy, applied to each resolved socket peer.
inline bool publicCrawlerAddress(const unsigned char* b, std::size_t size) {
    if (size == 4) {
        if(b[0]==0 || b[0]==10 || b[0]==127 || b[0]>=224 ||
           (b[0]==100 && b[1]>=64 && b[1]<=127) || (b[0]==169 && b[1]==254) ||
           (b[0]==172 && b[1]>=16 && b[1]<=31) || (b[0]==192 && b[1]==168) ||
           (b[0]==192 && b[1]==0 && (b[2]==0 || b[2]==2)) ||
           (b[0]==192 && b[1]==88 && b[2]==99) ||
           (b[0]==198 && (b[1]==18 || b[1]==19 || (b[1]==51 && b[2]==100))) ||
           (b[0]==203 && b[1]==0 && b[2]==113)) return false;
        return true;
    }
    if(size == 16) {
        if((b[0]&0xe0)!=0x20) return false; // also denies mapped IPv4, ULA, link local, multicast
        if(b[0]==0x20 && b[1]==0x02) return false; // 6to4 can encode a prohibited IPv4 peer
        if(b[0]==0x20 && b[1]==0x01 && ((b[2]&0xfe)==0 || (b[2]==0x0d && b[3]==0xb8))) return false;
        return true;
    }
    return false;
}
}
