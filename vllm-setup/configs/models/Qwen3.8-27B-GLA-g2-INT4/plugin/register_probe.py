import traceback
try:
    import qwen_mla
    print('import ok')
    qwen_mla.register()
    print('register ok')
except Exception:
    traceback.print_exc()
