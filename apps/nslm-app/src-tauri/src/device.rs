#[cfg(not(target_os = "android"))]
pub fn install() {
}

#[cfg(target_os = "android")]
mod android {
    use std::sync::{Arc, OnceLock};

    use jni::objects::{GlobalRef, JClass, JObject, JString, JValue};
    use jni::{JNIEnv, JavaVM};
    use nslm_core::tools::{set_device_host, DeviceHost};

    const DEVICE_TOOLS_CLASS: &str = "app.nslm.chat.DeviceTools";
    const TOOL_UNAVAILABLE: &str = "錯誤：這個工具現在不能用";

    struct AndroidCtx {
        vm: JavaVM,
        ctx: GlobalRef,
    }

    static ANDROID_CTX: OnceLock<AndroidCtx> = OnceLock::new();
    static SUPPORTED_CACHE: OnceLock<Vec<String>> = OnceLock::new();

    pub fn install() {
        static INSTALLED: OnceLock<()> = OnceLock::new();
        INSTALLED.get_or_init(|| {
            set_device_host(Some(DeviceHost {
                supported: Arc::new(supported_tools),
                run: Arc::new(run_device_tool),
            }));
        });
    }

    #[no_mangle]
    #[allow(non_snake_case)]
    pub extern "system" fn Java_app_nslm_chat_DeviceTools_nativeInit<'local>(
        env: JNIEnv<'local>,
        _class: JClass<'local>,
        ctx: JObject<'local>,
    ) {
        if ANDROID_CTX.get().is_some() || ctx.is_null() {
            return;
        }
        let vm = match env.get_java_vm() {
            Ok(vm) => vm,
            Err(_) => {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                return;
            }
        };
        let global = match env.new_global_ref(&ctx) {
            Ok(g) if !g.as_obj().is_null() => g,
            _ => {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                return;
            }
        };
        let _ = ANDROID_CTX.set(AndroidCtx { vm, ctx: global });
    }

    fn load_device_tools_class<'local>(
        env: &mut JNIEnv<'local>,
        ctx_obj: &JObject<'_>,
    ) -> jni::errors::Result<JClass<'local>> {
        let loader = env
            .call_method(ctx_obj, "getClassLoader", "()Ljava/lang/ClassLoader;", &[])?
            .l()?;
        if loader.is_null() {
            return Err(jni::errors::Error::NullPtr("getClassLoader"));
        }
        let cls_name = env.new_string(DEVICE_TOOLS_CLASS)?;
        let cls_obj = env
            .call_method(
                &loader,
                "loadClass",
                "(Ljava/lang/String;)Ljava/lang/Class;",
                &[JValue::Object(&*cls_name)],
            )?
            .l()?;
        if cls_obj.is_null() {
            return Err(jni::errors::Error::NullPtr("loadClass"));
        }
        Ok(JClass::from(cls_obj))
    }

    fn jni_supported<'local>(
        env: &mut JNIEnv<'local>,
        ctx_obj: &JObject<'static>,
    ) -> jni::errors::Result<String> {
        let cls = load_device_tools_class(env, ctx_obj)?;
        let ret = env
            .call_static_method(
                &cls,
                "supported",
                "(Landroid/content/Context;)Ljava/lang/String;",
                &[JValue::Object(ctx_obj)],
            )?
            .l()?;
        if ret.is_null() {
            return Err(jni::errors::Error::NullPtr("DeviceTools.supported"));
        }
        let jstr = JString::from(ret);
        let text: String = env.get_string(&jstr)?.into();
        Ok(text)
    }

    fn jni_run<'local>(
        env: &mut JNIEnv<'local>,
        ctx_obj: &JObject<'static>,
        name: &str,
        args_json: &str,
    ) -> jni::errors::Result<String> {
        let cls = load_device_tools_class(env, ctx_obj)?;
        let j_name = env.new_string(name)?;
        let j_args = env.new_string(args_json)?;
        let ret = env
            .call_static_method(
                &cls,
                "run",
                "(Landroid/content/Context;Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;",
                &[
                    JValue::Object(ctx_obj),
                    JValue::Object(&*j_name),
                    JValue::Object(&*j_args),
                ],
            )?
            .l()?;
        if ret.is_null() {
            return Err(jni::errors::Error::NullPtr("DeviceTools.run"));
        }
        let jstr = JString::from(ret);
        let text: String = env.get_string(&jstr)?.into();
        Ok(text)
    }

    fn with_jni<F>(f: F) -> Option<String>
    where
        F: FnOnce(&mut JNIEnv, &JObject<'static>) -> jni::errors::Result<String>,
    {
        let state = ANDROID_CTX.get()?;
        let mut env = state.vm.attach_current_thread().ok()?;
        let ctx_obj = state.ctx.as_obj();
        let res: jni::errors::Result<String> = env.with_local_frame(24, |env| f(env, ctx_obj));
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        res.ok()
    }

    fn supported_tools() -> Vec<String> {
        if let Some(cached) = SUPPORTED_CACHE.get() {
            return cached.clone();
        }
        let Some(raw) = with_jni(|env, ctx_obj| jni_supported(env, ctx_obj)) else {
            return SUPPORTED_CACHE.get().cloned().unwrap_or_default();
        };
        let Ok(list) = serde_json::from_str::<Vec<String>>(&raw) else {
            return SUPPORTED_CACHE.get().cloned().unwrap_or_default();
        };
        SUPPORTED_CACHE.get_or_init(|| list).clone()
    }

    fn run_device_tool(name: &str, args_json: &str) -> String {
        with_jni(|env, ctx_obj| jni_run(env, ctx_obj, name, args_json))
            .unwrap_or_else(|| TOOL_UNAVAILABLE.to_string())
    }

    #[cfg(debug_assertions)]
    mod debug_test {
        use jni::objects::{JObject, JString};
        use jni::sys::jstring;
        use jni::JNIEnv;
        use nslm_core::tools::{spec_line, Toolbox, DEVICE_TOOLS};
        use serde_json::Value;

        use super::{install, TOOL_UNAVAILABLE};

        fn to_jstring(env: &JNIEnv<'_>, text: &str) -> jstring {
            match env.new_string(text) {
                Ok(s) => s.into_raw(),
                Err(_) => {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    std::ptr::null_mut()
                }
            }
        }

        #[no_mangle]
        #[allow(non_snake_case)]
        pub extern "system" fn Java_app_nslm_chat_ToolTestReceiver_rustTool<'local>(
            mut env: JNIEnv<'local>,
            _this: JObject<'local>,
            name: JString<'local>,
            args: JString<'local>,
        ) -> jstring {
            install();

            let name_str: String = match env.get_string(&name) {
                Ok(s) => s.into(),
                Err(_) => {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    return to_jstring(&env, TOOL_UNAVAILABLE);
                }
            };
            let is_turn = name_str == "__turn__";
            let args_str: String = match env.get_string(&args) {
                Ok(s) => s.into(),
                Err(_) => {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    let msg = if is_turn {
                        crate::fake_turn::error_json("讀取參數失敗")
                    } else {
                        TOOL_UNAVAILABLE.to_string()
                    };
                    return to_jstring(&env, &msg);
                }
            };

            let out = std::panic::catch_unwind(|| {
                if is_turn {
                    return crate::fake_turn::run_turn(&args_str);
                }
                let mut toolbox = Toolbox::from_request(&Value::Null, &[]);
                if name_str == "__specs__" {
                    let allowed: Vec<String> =
                        DEVICE_TOOLS.iter().map(|s| (*s).to_string()).collect();
                    toolbox
                        .specs(&allowed, 2)
                        .iter()
                        .map(spec_line)
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    match serde_json::from_str::<Value>(&args_str) {
                        Ok(Value::Object(map)) => toolbox.run(&name_str, &map).0,
                        _ => "錯誤：參數格式不對".to_string(),
                    }
                }
            })
            .unwrap_or_else(|_| {
                if is_turn {
                    crate::fake_turn::error_json("假模型回合發生內部錯誤")
                } else {
                    TOOL_UNAVAILABLE.to_string()
                }
            });

            to_jstring(&env, &out)
        }
    }
}

#[cfg(target_os = "android")]
pub use android::install;
