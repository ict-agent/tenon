#include <memory>
#include <string>

#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void phylon_torch_npu_enqueue(
    const char* name,
    int (*fn)(void*),
    void (*dtor)(void*),
    void* ctx) {
  static const std::string kDefaultName("phylon_acl_launch");
  std::shared_ptr<void> holder(ctx, dtor);
  at_npu::native::OpCommand cmd;
  cmd.Name(name ? std::string(name) : kDefaultName)
      .SetCustomHandler([fn, holder = std::move(holder)]() -> int {
        return fn(holder.get());
      })
      .Run();
}
