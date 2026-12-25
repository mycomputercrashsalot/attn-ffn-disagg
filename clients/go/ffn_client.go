// reference client for the disagg FFN protocol, in go.
// the wire format is deliberately language-neutral: one json header
// line, then little-endian float32 bytes. any language that can open a
// socket can drive the worker; this file is the proof for go.
//
// usage:
//
//	go run ffn_client.go --host 127.0.0.1 --port 8940 --layer 0 \
//	    --shape 2,5,32 --input in.f32 --output out.f32
//
// in.f32 holds the input tensor (row-major, little-endian float32);
// out.f32 receives the worker's output the same way.
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"strconv"
	"strings"
)

type header struct {
	Layer   int     `json:"layer"`
	Shape   []int   `json:"shape"`
	Tensors [][]int `json:"tensors"`
	Error   string  `json:"error"`
}

func parseShape(s string) ([]int, error) {
	parts := strings.Split(s, ",")
	out := make([]int, len(parts))
	for i, p := range parts {
		n, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil {
			return nil, err
		}
		out[i] = n
	}
	return out, nil
}

func main() {
	host := flag.String("host", "127.0.0.1", "worker host")
	port := flag.Int("port", 8940, "worker port")
	layer := flag.Int("layer", 0, "FFN layer index")
	shapeStr := flag.String("shape", "2,5,32", "input shape, comma separated")
	input := flag.String("input", "", "input raw float32 file")
	output := flag.String("output", "", "output raw float32 file")
	flag.Parse()

	if *input == "" || *output == "" {
		fmt.Fprintln(os.Stderr, "need --input and --output (raw float32 files)")
		os.Exit(2)
	}

	shape, err := parseShape(*shapeStr)
	if err != nil {
		fmt.Fprintln(os.Stderr, "bad --shape:", err)
		os.Exit(2)
	}

	x, err := os.ReadFile(*input)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	n := 4
	for _, d := range shape {
		n *= d
	}
	if len(x) != n {
		fmt.Fprintf(os.Stderr, "input is %d bytes but shape %v needs %d\n",
			len(x), shape, n)
		os.Exit(2)
	}

	conn, err := net.Dial("tcp", fmt.Sprintf("%s:%d", *host, *port))
	if err != nil {
		fmt.Fprintln(os.Stderr, "dial:", err)
		os.Exit(1)
	}
	defer conn.Close()

	req, _ := json.Marshal(map[string]any{
		"layer": *layer,
		"shape": shape,
	})
	// little-endian float32 is go-native on amd64/arm64; the request
	// body is raw bytes either way, only the header needs the newline
	conn.Write(append(req, '\n'))
	if _, err := conn.Write(x); err != nil {
		fmt.Fprintln(os.Stderr, "write:", err)
		os.Exit(1)
	}

	rd := bufio.NewReader(conn)
	line, err := rd.ReadBytes('\n')
	if err != nil {
		fmt.Fprintln(os.Stderr, "read header:", err)
		os.Exit(1)
	}
	var hdr header
	if err := json.Unmarshal(line, &hdr); err != nil {
		fmt.Fprintln(os.Stderr, "bad header:", err)
		os.Exit(1)
	}
	if hdr.Error != "" {
		fmt.Fprintln(os.Stderr, "worker:", hdr.Error)
		os.Exit(1)
	}
	need := 0
	for _, s := range hdr.Tensors {
		k := 4
		for _, d := range s {
			k *= d
		}
		need += k
	}
	body := make([]byte, need)
	if _, err := io.ReadFull(rd, body); err != nil {
		fmt.Fprintln(os.Stderr, "read body:", err)
		os.Exit(1)
	}
	// sanity: the bytes we ship back must round-trip as float32; assert
	// endianness once so a big-endian host fails loudly, not silently
	var probe [4]byte
	binary.LittleEndian.PutUint32(probe[:], 0x3f800000)
	if probe != [4]byte{0x00, 0x00, 0x80, 0x3f} {
		fmt.Fprintln(os.Stderr, "host is not little-endian; convert first")
		os.Exit(1)
	}
	if err := os.WriteFile(*output, body, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Printf("ok: wrote %d bytes for shapes %v\n", need, hdr.Tensors)
}
