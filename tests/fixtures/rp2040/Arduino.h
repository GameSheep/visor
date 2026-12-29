#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cctype>
#define constrain(v,lo,hi) (std::min<long>((hi), std::max<long>((lo),(v))))
static uint32_t clock_ms = 1000;
static uint32_t millis(){ return clock_ms; }
static void delay(int ms){ clock_ms+=ms; }
static bool isDigit(char c){return std::isdigit(c);}
struct String : std::string {
  using std::string::string;
  String(const std::string &s):std::string(s){}
  void trim(){}
  void toLowerCase(){for(auto &c:*this) c=std::tolower(c);}
  long toInt() const{return std::atol(c_str());}
  int indexOf(const String& s) const {return int(find(s));}
  int indexOf(char c,int i) const {return int(find(c,i));}
  String substring(int i,int j) const {return substr(i,j-i);}
};
struct Stream {
  std::string buf;
  void begin(int){}
  operator bool(){return true;}
  int available(){return 0;}
  int read(){return -1;}
  void print(const String& s){buf+=s;}
  void print(unsigned long v){buf+=std::to_string(v);}
} Serial;
