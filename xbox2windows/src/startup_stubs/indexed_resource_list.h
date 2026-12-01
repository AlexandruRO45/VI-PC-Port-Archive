#pragma once

#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

// Ordered storage for barrier emission, with average constant-time resource lookup.
// Callers serialize access and must not change an entry's resource key.
template<class Key, class Value, class KeyOf>
class IndexedResourceList {
    std::vector<Value> values_;
    std::unordered_map<Key, std::size_t> index_;
public:
    using iterator = typename std::vector<Value>::iterator;
    using const_iterator = typename std::vector<Value>::const_iterator;
    iterator begin() { return values_.begin(); }
    iterator end() { return values_.end(); }
    const_iterator begin() const { return values_.begin(); }
    const_iterator end() const { return values_.end(); }
    std::size_t size() const { return values_.size(); }
    bool empty() const { return values_.empty(); }
    Value& back() { return values_.back(); }
    void reserve(std::size_t size) { values_.reserve(size); index_.reserve(size); }
    void clear() { values_.clear(); index_.clear(); }
    iterator find(Key key) {
        auto it = index_.find(key);
        return it == index_.end() ? end() : begin() + it->second;
    }
    template<class... Args> void emplace_back(Args&&... args) {
        values_.emplace_back(std::forward<Args>(args)...);
        try {
            if (!index_.emplace(KeyOf{}(values_.back()), values_.size() - 1).second) {
                values_.pop_back();
                throw std::logic_error("duplicate resource");
            }
        } catch (...) {
            // The duplicate case has already removed its value.
            if (values_.size() > index_.size()) values_.pop_back();
            throw;
        }
    }
    void push_back(Value value) { emplace_back(std::move(value)); }
    void erase(iterator pos) {
        const auto offset = static_cast<std::size_t>(pos - begin());
        index_.erase(KeyOf{}(*pos));
        values_.erase(pos);
        for (auto i = offset; i < values_.size(); ++i) index_.find(KeyOf{}(values_[i]))->second = i;
    }
};
