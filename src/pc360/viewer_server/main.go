// Cave viewer: portable local web server for the 360 video + map viewer (Mac, Windows, Linux).
//
// Serves <root>/files/app on / and <root>/files/data on /data/ (HTTP range requests, so videos seek
// instantly), on http://127.0.0.1:8360/ (or the next free port), and opens it in the browser.
// <root> defaults to the folder holding this program. Close the window (or Ctrl+C) to stop.
//
// Build (from the project root, Go in ~/Tools/go): see src/pc360/viewer_bundle.py.
package main

import (
	"flag"
	"fmt"
	"mime"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"time"
)

func openBrowser(url string) {
	switch runtime.GOOS {
	case "darwin":
		exec.Command("open", url).Start()
	case "windows":
		for _, edge := range []string{
			`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`,
			`C:\Program Files\Microsoft\Edge\Application\msedge.exe`} {
			if _, err := os.Stat(edge); err == nil {
				exec.Command(edge, "--app="+url, "--start-maximized").Start()
				return
			}
		}
		exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
	default:
		exec.Command("xdg-open", url).Start()
	}
}

func noCache(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-cache")
		h.ServeHTTP(w, r)
	})
}

// ours reports whether a viewer already answers on this address.
func ours(addr string) bool {
	c := http.Client{Timeout: 2 * time.Second}
	r, err := c.Get("http://" + addr + "/data/data.json")
	if err != nil {
		return false
	}
	r.Body.Close()
	return r.StatusCode == 200
}

func fail(msg string) {
	fmt.Println("ERROR:", msg)
	fmt.Println("Press Enter to close.")
	fmt.Scanln()
	os.Exit(1)
}

func main() {
	exe, _ := os.Executable()
	exe, _ = filepath.EvalSymlinks(exe)
	root := flag.String("root", filepath.Dir(exe), "bundle folder (contains files/app and files/data)")
	port := flag.Int("port", 8360, "first port to try")
	noOpen := flag.Bool("no-open", false, "do not open the browser")
	flag.Parse()

	app := filepath.Join(*root, "files", "app")
	data := filepath.Join(*root, "files", "data")
	if _, err := os.Stat(filepath.Join(data, "data.json")); err != nil {
		fail("cannot find " + filepath.Join(data, "data.json") + ". Keep this program inside the viewer folder.")
	}
	for ext, t := range map[string]string{".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
		".css": "text/css; charset=utf-8", ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg",
		".mp4": "video/mp4", ".svg": "image/svg+xml"} {
		mime.AddExtensionType(ext, t)
	}
	mux := http.NewServeMux()
	mux.Handle("/data/", noCache(http.StripPrefix("/data/", http.FileServer(http.Dir(data)))))
	mux.Handle("/", noCache(http.FileServer(http.Dir(app))))

	var ln net.Listener
	var addr string
	for p := *port; p < *port+20; p++ {
		addr = fmt.Sprintf("127.0.0.1:%d", p)
		l, err := net.Listen("tcp", addr)
		if err == nil {
			ln = l
			break
		}
		if ours(addr) { // already running: just open another window
			fmt.Println("The viewer is already running on http://" + addr + "/")
			if !*noOpen {
				openBrowser("http://" + addr + "/")
			}
			time.Sleep(2 * time.Second)
			return
		}
	}
	if ln == nil {
		fail("no free port found")
	}
	url := "http://" + addr + "/"
	fmt.Println("Cave viewer is running on " + url)
	fmt.Println("If the browser did not open, open that address in Safari, Chrome or Edge.")
	fmt.Println("Keep this window open while you use the viewer; close it to stop.")
	if !*noOpen {
		go func() { time.Sleep(300 * time.Millisecond); openBrowser(url) }()
	}
	if err := http.Serve(ln, mux); err != nil {
		fail(err.Error())
	}
}
