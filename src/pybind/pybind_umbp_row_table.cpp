// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "umbp/local/row_table/row_table.h"

namespace py = pybind11;

namespace mori {
using namespace umbp;

namespace {

// Python owns the store through this: close() must be able to release it (its
// threads, the GPU mappings) at a chosen point, not when the last reference
// happens to go.
struct PyRowTableStore {
  std::unique_ptr<RowTableStore> store;

  RowTableStore& get() {
    if (!store) throw std::runtime_error("UMBPRowTableStore is closed");
    return *store;
  }
};

struct PyRowTableWriter {
  std::unique_ptr<RowTableWriter> writer;

  RowTableWriter& get() {
    if (!writer) throw std::runtime_error("UMBPRowTableWriter is closed");
    return *writer;
  }
};

}  // namespace

void RegisterMoriUmbpRowTable(py::module_& m) {
  py::class_<RowTableConfig>(m, "UMBPRowTableConfig")
      .def(py::init<>())
      .def_readwrite("dirs", &RowTableConfig::dirs)
      .def_readwrite("cols", &RowTableConfig::cols)
      .def_readwrite("max_positions", &RowTableConfig::max_positions)
      .def_readwrite("cache_rows", &RowTableConfig::cache_rows)
      .def_readwrite("shared_name", &RowTableConfig::shared_name)
      .def_readwrite("sharer", &RowTableConfig::sharer)
      .def_readwrite("busy_poll", &RowTableConfig::busy_poll)
      .def_readwrite("readahead_tables", &RowTableConfig::readahead_tables)
      .def_readwrite("device_map", &RowTableConfig::device_map)
      .def_readwrite("self_test", &RowTableConfig::self_test)
      .def_readwrite("trace_path", &RowTableConfig::trace_path);

  m.attr("UMBP_ROW_TABLE_MAX_SHARERS") = kRowTableMaxSharers;

  py::class_<RowTableGeometry>(m, "UMBPRowTableGeometry")
      .def_readonly("row_bytes", &RowTableGeometry::row_bytes)
      .def_readonly("aux_bytes", &RowTableGeometry::aux_bytes)
      .def_readonly("rows_per_object", &RowTableGeometry::rows_per_object)
      .def_readonly("dirs", &RowTableGeometry::dirs)
      .def_readonly("table_rows", &RowTableGeometry::table_rows);

  py::class_<RowTablePointers::Table>(m, "UMBPRowTableCachePointers")
      .def_readonly("rows", &RowTablePointers::Table::rows)
      .def_readonly("aux", &RowTablePointers::Table::aux);

  py::class_<RowTablePointers>(m, "UMBPRowTablePointers")
      .def_readonly("ids", &RowTablePointers::ids)
      .def_readonly("slots", &RowTablePointers::slots)
      .def_readonly("meta", &RowTablePointers::meta)
      .def_readonly("done", &RowTablePointers::done)
      .def_readonly("polls", &RowTablePointers::polls)
      .def_readonly("tables", &RowTablePointers::tables);

  py::class_<RowTableStats>(m, "UMBPRowTableStats")
      .def_readonly("requests", &RowTableStats::requests)
      .def_readonly("lookups", &RowTableStats::lookups)
      .def_readonly("misses", &RowTableStats::misses)
      .def_readonly("readahead_hits", &RowTableStats::readahead_hits)
      .def_readonly("readahead_expired", &RowTableStats::readahead_expired)
      .def_readonly("readahead_rows", &RowTableStats::readahead_rows)
      .def_readonly("readahead_reads", &RowTableStats::readahead_reads)
      .def_readonly("readahead_dropped", &RowTableStats::readahead_dropped)
      .def_readonly("prefetch_rejected", &RowTableStats::prefetch_rejected)
      .def_readonly("readahead_queued", &RowTableStats::readahead_queued)
      .def_readonly("invalid_ids", &RowTableStats::invalid_ids)
      .def_readonly("failed_reads", &RowTableStats::failed_reads)
      .def_readonly("bad_requests", &RowTableStats::bad_requests);

  py::class_<PyRowTableStore>(m, "UMBPRowTableStore")
      // Opened on the calling thread: with device_map its current GPU is the one
      // the buffers are mapped for.
      .def(py::init([](const RowTableConfig& config) {
             std::string error;
             std::unique_ptr<RowTableStore> store;
             {
               py::gil_scoped_release release;
               store = RowTableStore::Open(config, &error);
             }
             if (!store) throw std::runtime_error(error);
             return PyRowTableStore{std::move(store)};
           }),
           py::arg("config"))
      .def_property_readonly("geometry",
                             [](PyRowTableStore& self) { return self.get().geometry(); })
      .def_property_readonly("pointers",
                             [](PyRowTableStore& self) { return self.get().pointers(); })
      .def_property_readonly("table_slots",
                             [](PyRowTableStore& self) { return self.get().table_slots(); })
      .def(
          "prefetch_ptr",
          [](PyRowTableStore& self, uintptr_t ids, int64_t positions, int first_table, int k,
             bool urgent) {
            return self.get().Prefetch(reinterpret_cast<const int64_t*>(ids), positions,
                                       first_table, k, urgent);
          },
          py::arg("ids"), py::arg("positions"), py::arg("first_table"), py::arg("k"),
          py::arg("urgent") = false,
          "Queue int64 ids [positions, k, cols] at host address `ids` (copied) for read-ahead. "
          "An urgent job (ids the next request needs) goes behind the job in progress and the "
          "urgent jobs before it. False when the queue is full or the shape does not fit.")
      .def("stats", [](PyRowTableStore& self) { return self.get().Stats(); })
      .def(
          "close",
          [](PyRowTableStore& self) {
            py::gil_scoped_release release;
            self.store.reset();
          },
          "Stop the store's threads and release its buffers. The pointers are dead afterwards.");

  py::class_<PyRowTableWriter>(m, "UMBPRowTableWriter")
      .def(py::init([](const std::vector<std::string>& dirs, uint32_t row_bytes, uint32_t aux_bytes,
                       uint64_t rows_per_object, uint64_t capacity_per_dir) {
             std::string error;
             auto writer = RowTableWriter::Open(dirs, row_bytes, aux_bytes, rows_per_object,
                                                capacity_per_dir, &error);
             if (!writer) throw std::runtime_error(error);
             return PyRowTableWriter{std::move(writer)};
           }),
           py::arg("dirs"), py::arg("row_bytes"), py::arg("aux_bytes"),
           py::arg("rows_per_object") = 0, py::arg("capacity_per_dir") = uint64_t{1} << 40)
      .def_property_readonly("rows_per_object",
                             [](PyRowTableWriter& self) { return self.get().rows_per_object(); })
      .def(
          "write_ptr",
          [](PyRowTableWriter& self, int table, uint64_t first_row, uintptr_t rows, uintptr_t aux,
             uint64_t n_rows) {
            std::string error;
            bool ok;
            {
              py::gil_scoped_release release;
              ok = self.get().Write(table, first_row, reinterpret_cast<const void*>(rows),
                                    reinterpret_cast<const void*>(aux), n_rows, &error);
            }
            if (!ok) throw std::runtime_error(error);
          },
          py::arg("table"), py::arg("first_row"), py::arg("rows"), py::arg("aux"),
          py::arg("n_rows"),
          "Rows [first_row, first_row + n_rows) of `table` from host addresses `rows` "
          "[n_rows, row_bytes] and `aux` [n_rows, aux_bytes]. first_row must be a multiple of "
          "rows_per_object.")
      .def(
          "finish",
          [](PyRowTableWriter& self, const std::vector<uint64_t>& table_rows) {
            std::string error;
            if (!self.get().Finish(table_rows, &error)) throw std::runtime_error(error);
          },
          py::arg("table_rows") = std::vector<uint64_t>{},
          "Record the table's geometry; a table cannot be opened without it.")
      .def("close", [](PyRowTableWriter& self) { self.writer.reset(); });
}

}  // namespace mori
