#pragma once

#include "common/types.hpp"
#ifdef MSE_GPU_FLAT_RESIDENCY
#include "gpu/flat_residency.hpp"
#endif
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mse {

class VectorRepository {
public:
    // Borrows the repository and the query. Both must outlive the scorer
    // and remain unchanged during scoring. The query norm is cached here.
    class CosineQuery {
    public:
        float scoreIncludingDeleted(std::uint32_t doc_id,
                                    bool* is_live = nullptr) const noexcept;
        bool scoreLive(std::uint32_t doc_id, float& score) const noexcept;
        bool scoreLiveAtRow(std::size_t row, float& score) const noexcept;
        float scoreIncludingDeletedAtRow(std::size_t row,
                                         bool* is_live = nullptr) const noexcept;

    private:
        friend class VectorRepository;
        CosineQuery(const VectorRepository& repository,
                    const std::vector<float>& query) noexcept;
        float scoreRow(std::size_t row) const noexcept;

        const VectorRepository* repository_ = nullptr;
        const std::vector<float>* query_ = nullptr;
        double query_norm_ = 0.0;
        bool query_shape_valid_ = false;
    };

    CosineQuery prepareCosineQuery(const std::vector<float>& query) const & noexcept {
        return CosineQuery(*this, query);
    }
    CosineQuery prepareCosineQuery(const std::vector<float>&&) const & = delete;
    CosineQuery prepareCosineQuery(const std::vector<float>&) const && = delete;

    explicit VectorRepository(std::size_t dimensions = 0);

    void clear();
    bool setDimensions(std::size_t dimensions);
    std::size_t dimensions() const noexcept { return dimensions_; }
    std::size_t size() const noexcept { return doc_ids_.size(); }

    bool add(std::uint32_t doc_id, const std::vector<float>& vector);
    bool remove(std::uint32_t doc_id);
    bool containsStored(std::uint32_t doc_id) const;
    bool contains(std::uint32_t doc_id) const;
    std::size_t rowOf(std::uint32_t doc_id) const;
    std::uint32_t docIdAt(std::size_t row) const;

    float cosine(std::uint32_t doc_id, const std::vector<float>& query) const;
    float cosineIncludingDeleted(std::uint32_t doc_id, const std::vector<float>& query) const;
    // Scores a batch using one query norm and cached norms of FP16-stored rows.
    // Output scores preserve input ID order. Missing/deleted IDs score zero.
    void cosineBatch(const std::vector<std::uint32_t>& doc_ids,
                     const std::vector<float>& query,
                     std::vector<float>& scores) const;
    void copyVector(std::uint32_t doc_id, std::vector<float>& out) const;
    const std::vector<std::uint16_t>& rawHalfData() const noexcept { return data_; }
    const std::vector<std::uint32_t>& rawDocIds() const noexcept { return doc_ids_; }
    const std::vector<std::uint8_t>& rawDeleted() const noexcept { return deleted_; }

    bool save(const std::string& path) const;
    bool load(const std::string& path);

private:
    friend class ANNManager;
    friend class AddTransaction;
    // Called under the device-generation write guard when residency is enabled.
    bool appendRow(std::uint32_t doc_id, const std::vector<float>& vector);
    void undoLastAdd(std::size_t previous_width) noexcept;
    void truncateRows(std::size_t rows, std::size_t half_values) noexcept;
    float cosineImpl(std::uint32_t doc_id,
                     const std::vector<float>& query,
                     bool include_deleted) const;

#ifdef MSE_GPU_FLAT_RESIDENCY
    friend class FlatIndex;
    mutable GpuFlatGeneration gpu_generation_;
#endif
    std::size_t dimensions_ = 0;
    std::vector<std::uint32_t> doc_ids_;
    std::vector<std::uint16_t> data_;
    // Norms of decoded FP16 rows, cached at ingestion/load time. This avoids
    // recomputing sqrt(row_norm_squared) for every query and row.
    std::vector<double> norm_by_row_;
    std::unordered_map<std::uint32_t, std::size_t> row_by_doc_;
    std::vector<std::uint8_t> deleted_;
};

} // namespace mse
