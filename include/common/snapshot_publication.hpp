#pragma once
// Flush snapshot components before publishing a same-volume generation.
#include <filesystem>
#include <stdexcept>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#endif
namespace mse::snapshot {
class WriterLease {
public:
    explicit WriterLease(const std::filesystem::path& path) {
        static constexpr char marker[]="DEEPSEEKR-PENDING 1\n";
#ifdef _WIN32
        handle_=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(handle_==INVALID_HANDLE_VALUE)throw std::runtime_error("Cannot create snapshot writer lease");
        DWORD written=0;
        if(!WriteFile(handle_,marker,sizeof(marker)-1,&written,nullptr) || written!=sizeof(marker)-1){close();throw std::runtime_error("Cannot write snapshot writer lease");}
#else
        handle_=::open(path.c_str(),O_CREAT|O_EXCL|O_RDWR,0600);
        if(handle_<0)throw std::runtime_error("Cannot create snapshot writer lease");
        if(::flock(handle_,LOCK_EX|LOCK_NB)!=0 || ::write(handle_,marker,sizeof(marker)-1)!=sizeof(marker)-1){close();throw std::runtime_error("Cannot lock snapshot writer lease");}
#endif
    }
    WriterLease(const WriterLease&)=delete;
    WriterLease& operator=(const WriterLease&)=delete;
    ~WriterLease(){close();}
    void close() noexcept {
#ifdef _WIN32
        if(handle_!=INVALID_HANDLE_VALUE){CloseHandle(handle_);handle_=INVALID_HANDLE_VALUE;}
#else
        if(handle_>=0){::close(handle_);handle_=-1;}
#endif
    }
private:
#ifdef _WIN32
    HANDLE handle_=INVALID_HANDLE_VALUE;
#else
    int handle_=-1;
#endif
};
inline void syncFile(const std::filesystem::path& path) {
#ifdef _WIN32
    const auto file=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(file==INVALID_HANDLE_VALUE)throw std::runtime_error("Cannot open snapshot component for flush");
    const bool okay=FlushFileBuffers(file)!=0;CloseHandle(file);
#else
    const int file=::open(path.c_str(),O_RDWR);
    if(file<0)throw std::runtime_error("Cannot open snapshot component for flush");
    const bool okay=::fsync(file)==0;::close(file);
#endif
    if(!okay)throw std::runtime_error("Snapshot component flush failed");
}
inline bool syncDirectory(const std::filesystem::path& path) {
#ifdef _WIN32
    (void)path;
    // Windows has no equivalent portable directory fsync contract here.
    return false;
#else
    const int fd=::open(path.c_str(),O_RDONLY|O_DIRECTORY);
    if(fd<0)return false;
    const bool okay=::fsync(fd)==0;::close(fd);return okay;
#endif
}
inline void publishNoReplace(const std::filesystem::path& from,const std::filesystem::path& to) {
#ifdef _WIN32
    if(MoveFileExW(from.c_str(),to.c_str(),MOVEFILE_WRITE_THROUGH))return;
    const std::error_code error(static_cast<int>(GetLastError()),std::system_category());
#elif defined(__linux__) && defined(SYS_renameat2)
    if(::syscall(SYS_renameat2,AT_FDCWD,from.c_str(),AT_FDCWD,to.c_str(),1)==0)return; // RENAME_NOREPLACE
    const std::error_code error(errno,std::generic_category());
#else
    const std::error_code error=std::make_error_code(std::errc::operation_not_supported);
#endif
    throw std::filesystem::filesystem_error("Atomic no-replace snapshot publication failed",from,to,error);
}
}
