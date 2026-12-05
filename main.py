def binary_search(arr, target):
    """
    在给定的有序数组 arr 中查找目标值 target。

    参数:
        arr (List[int]): 有序数组，其中存放的是整数列表。
        target (int): 目标值，需要在数组中查找。

    返回值:
        int: 如果 target 存在于数组中，则返回该元素的下标；否则返回 -1。
    """
    left = 0
    right = len(arr) - 1

    while left <= right:
        mid = left + (right - left) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1


# 示例用法
if __name__ == "__main__":
    # 创建一个示例有序数组
    example_array = [3, 5, 7, 9, 11]

    # 找到数组中的目标值
    result = binary_search(example_array, 7)
    target = 5
    print(f"目标值 {target} 在数组中的下标为: {result}")