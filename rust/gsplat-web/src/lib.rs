#![cfg(target_arch = "wasm32")]

use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::Response;
use web_sys::console;

fn log(msg: &str) {
    console::log_1(&JsValue::from_str(msg));
}

#[wasm_bindgen(start)]
pub async fn start() -> Result<(), JsValue> {
    console_error_panic_hook::set_once();

    let win = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    let scene_url = scene_url_from_query(&win).unwrap_or_else(|| "scene.ply".to_string());
    log(&format!("gsplat-web: fetching {scene_url}"));

    let resp_value = JsFuture::from(win.fetch_with_str(&scene_url)).await?;
    let resp: Response = resp_value.dyn_into()?;
    if !resp.ok() {
        return Err(JsValue::from_str(&format!(
            "fetch {scene_url} failed with status {}",
            resp.status()
        )));
    }
    let array_buffer = JsFuture::from(resp.array_buffer()?).await?;
    let bytes = js_sys::Uint8Array::new(&array_buffer).to_vec();
    log(&format!("gsplat-web: got {} bytes", bytes.len()));

    let gaussians = gsplat_io::read_scene_bytes(&scene_url, &bytes);
    log(&format!(
        "gsplat-web: parsed {} gaussians, sh degree {}; handing to viewer",
        gaussians.count(),
        gaussians.sh_degree.get(),
    ));
    // Web path doesn't fetch a sidecar transform; pass identity. (A future
    // change could HTTP-GET `<scene>.transform.txt` and apply it.)
    gsplat_viewer::run_app(gaussians, glam::Mat4::IDENTITY);
    Ok(())
}

fn scene_url_from_query(win: &web_sys::Window) -> Option<String> {
    let search = win.location().search().ok()?;
    let q = search.strip_prefix('?').unwrap_or(&search);
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "scene"
        {
            return Some(v.replace("%20", " "));
        }
    }
    None
}
